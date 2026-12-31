/* Ensure stdin/stdout operate in raw binary mode on Windows so framed IPC
 * payloads containing 0x0A or 0x1A are never mutated or truncated by CRT text
 * mode translation. Compiled and linked only on Windows hosts. */
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <stdio.h>

__attribute__((constructor)) static void proofline_tcb_win_binary_stdio(void) {
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
}
#endif
