#include <proofline/tcb_process_client.hpp>

#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

using proofline::tcb::TcbProcessClient;
using proofline::tcb::encode_hex_header;
using proofline::tcb::parse_hex_header;

static void test_hex_framing() {
    const auto h0 = encode_hex_header(0);
    assert(h0.has_value());
    assert(std::string_view(h0->data(), h0->size()) == "00000000:");
    assert(parse_hex_header(std::string_view(h0->data(), h0->size())) == 0u);

    const auto h4 = encode_hex_header(4);
    assert(h4.has_value());
    assert(std::string_view(h4->data(), h4->size()) == "00000004:");
    assert(parse_hex_header("00000004:") == 4u);
    assert(parse_hex_header("000000FF:") == 255u);
    assert(parse_hex_header("000000ff:") == 255u);

    assert(!parse_hex_header("00000004"));     // missing colon
    assert(!parse_hex_header("0000000g:"));    // invalid hex digit
    assert(!parse_hex_header("00000004;"));    // bad delimiter
    assert(!parse_hex_header("ffffffff:"));    // exceeds kMaxFrameBytes
    assert(!encode_hex_header(proofline::tcb::kMaxFrameBytes + 1).has_value());
}

static void test_fail_closed_without_binary() {
    TcbProcessClient missing("/definitely/nonexistent/proofline-tcb-binary", {"--framed"}, 100);
    const auto v = missing.check("epilogue|1|bias||bias|1");
    assert(!v.verified);
    assert(v.raw_response.rfind("REJECTED|", 0) == 0);
}

#ifndef _WIN32
static void test_posix_fault_injection() {
    // Hanging process -> strict timeout fail-closed
    if (std::filesystem::exists("/bin/sleep")) {
        TcbProcessClient hung("/bin/sleep", {"10"}, 60);
        const auto v = hung.check("epilogue|1|bias||bias|1");
        assert(!v.verified);
        assert(v.raw_response.find("timeout_fail_closed") != std::string::npos);
        assert(v.latency_us >= 35000.0 && v.latency_us < 1000000.0);
    }
    // Immediate exit -> EOF fail-closed
    if (std::filesystem::exists("/bin/true")) {
        TcbProcessClient crasher("/bin/true", {}, 100);
        const auto v = crasher.check("epilogue|1|bias||bias|1");
        assert(!v.verified);
        assert(v.raw_response.find("fail_closed") != std::string::npos);
    }
}
#endif

static std::string locate_optional_tcb_binary() {
    if (const char* env = std::getenv("PROOFLINE_TCB_BIN"); env != nullptr && env[0] != '\0') {
        if (std::filesystem::exists(env)) return std::string(env);
    }
    return {};
}

static void test_live_lean_tcb_if_present() {
    const std::string bin = locate_optional_tcb_binary();
    if (bin.empty()) return;

    TcbProcessClient cli(bin);
    assert(cli.ping());

    const auto v_ok = cli.check("epilogue|1|bias|fp8_quant|bias,fp8_quant|1");
    assert(v_ok.verified);
    const auto v_bad = cli.check("epilogue|1|bias,fp8_quant||bias,fp8_quant|1");
    assert(!v_bad.verified);
    assert(v_bad.raw_response.find("non_tile_local_epilogue") != std::string::npos);

    // Algorithm 5 (matrix_chain) & Algorithm 6 (revolve_window) parity from C++23
    const auto v_mc = cli.check("matrix_chain|256,16,256,16|0,1,*,2,*|0,1,2,*,*");
    assert(v_mc.verified && v_mc.raw_response.find("flops=4194304->262144") != std::string::npos);
    const auto v_mc_bad = cli.check("matrix_chain|256,16,256,16|0,1,2,*,*|0,1,*,2,*");
    assert(!v_mc_bad.verified);
    const auto v_rev = cli.check(
        "revolve_window|16|4|4,8,12|block|"
        "NoTorchFunctionMode,NoTorchDispatchMode,NoForwardAD,NoHooks,"
        "StepSharedWeights,ZeroClockLeak,NoMutableBuffers");
    assert(v_rev.verified);
    const auto v_rev_bad = cli.check(
        "revolve_window|16|2|4,8,12|block|"
        "NoTorchFunctionMode,NoTorchDispatchMode,NoForwardAD,NoHooks,"
        "StepSharedWeights,ZeroClockLeak,NoMutableBuffers");
    assert(!v_rev_bad.verified);

    // Newline injection rejected without desynchronizing stream
    const auto v_nl = cli.check("epilogue|1|bias||bias|1\nping");
    assert(!v_nl.verified && v_nl.raw_response.find("illegal_newline") != std::string::npos);
    assert(cli.ping());

    // Invalid UTF-8 rejected cleanly without desynchronizing stream
    const std::uint8_t bad_utf8[4] = {0xFF, 0xFE, 0xC0, 0xAF};
    const auto v_utf = cli.send_raw_bytes(bad_utf8, sizeof(bad_utf8));
    assert(!v_utf.verified && v_utf.raw_response.find("invalid_utf8") != std::string::npos);
    assert(cli.ping());

#ifndef _WIN32
    // Mid-session SIGKILL -> automatic respawn + recovery
    const pid_t victim = cli.child_pid();
    assert(victim > 0);
    ::kill(victim, SIGKILL);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto v_rec = cli.check("epilogue|1|bias||bias|1");
    assert(v_rec.verified && v_rec.recovered_from_fault && cli.respawn_count() == 1);
    assert(cli.child_pid() != victim);
#endif
}

int main() {
    test_hex_framing();
    test_fail_closed_without_binary();
#ifndef _WIN32
    test_posix_fault_injection();
#endif
    test_live_lean_tcb_if_present();
    return 0;
}
