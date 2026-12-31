import DagTcb

/-!
# DagTcbCli.lean

Zero-Lean-dependency native executable (`proofline-tcb`) for Proofline's
Minimal Trusted Computing Base (TCB).

Wire protocol (`--framed`, shared identically by Python and C++23 clients):
  - Fixed 9-byte ASCII header: `<8 lowercase hex digits><':'>` (e.g. `00000004:`)
  - Exact `<length>` raw UTF-8 payload bytes (capped at 4 MiB)
  - Response uses the exact same 9-byte header + UTF-8 payload followed by `flush`.

Properties:
  - Header contains only `[0-9a-f:]` (never CR/LF or non-ASCII bytes), eliminating
    endianness bugs and text-mode header corruption across Linux/macOS/Windows.
  - Immune to newline injection inside payloads; rejects invalid UTF-8 or oversize
    frames fail-closed without desynchronizing subsequent frames.
-/

private def kMaxFrameBytes : Nat := 4 * 1024 * 1024

private def hexVal (b : UInt8) : Option Nat :=
  let v := b.toNat
  if 48 ≤ v && v ≤ 57 then some (v - 48)       -- '0'..'9'
  else if 97 ≤ v && v ≤ 102 then some (v - 87) -- 'a'..'f'
  else if 65 ≤ v && v ≤ 70 then some (v - 55)  -- 'A'..'F'
  else none

private def hexDigit (n : Nat) : UInt8 :=
  let d := n % 16
  if d < 10 then UInt8.ofNat (48 + d) else UInt8.ofNat (87 + d)

private def parseHexHeader (hdr : ByteArray) : Option Nat := do
  if hdr.size != 9 then none
  if hdr.get! 8 != 58 then none -- ':'
  let mut acc : Nat := 0
  for i in [:8] do
    let d ← hexVal (hdr.get! i)
    acc := acc * 16 + d
  pure acc

private def encodeHexHeader (n : Nat) : ByteArray :=
  ByteArray.mk #[
    hexDigit (n / 268435456),
    hexDigit (n / 16777216),
    hexDigit (n / 1048576),
    hexDigit (n / 65536),
    hexDigit (n / 4096),
    hexDigit (n / 256),
    hexDigit (n / 16),
    hexDigit n,
    UInt8.ofNat 58 -- ':'
  ]

private partial def readExact (s : IO.FS.Stream) (n : Nat) (acc : ByteArray := ByteArray.empty) :
    IO (Option ByteArray) := do
  if acc.size >= n then
    return some acc
  let chunk ← s.read (USize.ofNat (n - acc.size))
  if chunk.isEmpty then
    return none
  readExact s n (acc ++ chunk)

private def writeFrame (stdout : IO.FS.Stream) (msg : String) : IO Unit := do
  let payload := msg.toUTF8
  stdout.write (encodeHexHeader payload.size)
  stdout.write payload
  stdout.flush

open Proofline.DagTCB in
private def runFramedLoop : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat do
    let some hdr ← readExact stdin 9
      | break
    let some len := parseHexHeader hdr
      | writeFrame stdout "REJECTED|protocol|malformed_hex_header"
        return 2
    if len == 0 then
      writeFrame stdout "REJECTED|protocol|empty_frame"
    else if len > kMaxFrameBytes then
      writeFrame stdout "REJECTED|protocol|frame_too_large"
      return 2
    else
      let some body ← readExact stdin len
        | return 3 -- truncated frame on EOF -> fail-closed exit
      match String.fromUTF8? body with
      | none =>
        writeFrame stdout "REJECTED|protocol|invalid_utf8"
      | some req =>
        writeFrame stdout (checkRequest req)
  return 0

open Proofline.DagTCB in
def main (args : List String) : IO UInt32 := do
  match args with
  | ["--framed"] => runFramedLoop
  | [req] =>
    let out := checkRequest req
    IO.println out
    (← IO.getStdout).flush
    pure (if out.startsWith "VERIFIED|" || out.startsWith "PONG|" then 0 else 1)
  | _ =>
    let stdin ← IO.getStdin
    let stdout ← IO.getStdout
    let mut rc : UInt32 := 0
    repeat do
      let line ← stdin.getLine
      if line.isEmpty then break
      let trimmed := line.trimAscii.toString
      if !trimmed.isEmpty then
        let out := checkRequest trimmed
        stdout.putStrLn out
        stdout.flush
        if !out.startsWith "VERIFIED|" && !out.startsWith "PONG|" then
          rc := 1
    pure rc
