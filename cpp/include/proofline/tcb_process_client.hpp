#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace proofline::tcb {

inline constexpr std::uint32_t kMaxFrameBytes = 4u * 1024u * 1024u;
inline constexpr std::size_t kHeaderBytes = 9;

struct Verdict {
    bool verified{false};
    std::string raw_response;
    double latency_us{0.0};
    bool recovered_from_fault{false};
};

inline std::optional<std::array<char, kHeaderBytes>> encode_hex_header(std::size_t len) noexcept {
    if (len > kMaxFrameBytes) return std::nullopt;
    static constexpr char kHex[] = "0123456789abcdef";
    std::array<char, kHeaderBytes> out{};
    for (int i = 7; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = kHex[len & 0xFu];
        len >>= 4u;
    }
    out[8] = ':';
    return out;
}

inline std::optional<std::uint32_t> parse_hex_header(std::string_view hdr) noexcept {
    if (hdr.size() != kHeaderBytes || hdr[8] != ':') return std::nullopt;
    std::uint32_t acc = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        const unsigned char c = static_cast<unsigned char>(hdr[i]);
        std::uint32_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<std::uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<std::uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<std::uint32_t>(c - 'A' + 10);
        else return std::nullopt;
        acc = (acc << 4u) | d;
    }
    return acc <= kMaxFrameBytes ? std::optional<std::uint32_t>{acc} : std::nullopt;
}

/**
 * Cross-platform C++23 RAII persistent subprocess client for `proofline-tcb --framed`.
 *
 * Uses the exact same 9-byte ASCII hex framing (`<8-hex>:<utf8>`) as Python's
 * `ProoflineTcbClient`, enforces strict per-request timeouts, and fails closed
 * on spawn failure, broken pipe, truncated EOF, child crash, or hang timeout.
 */
class TcbProcessClient {
public:
    explicit TcbProcessClient(std::string binary_path,
                              std::vector<std::string> extra_args = {"--framed"},
                              int timeout_ms = 500)
        : binary_path_(std::move(binary_path)),
          extra_args_(std::move(extra_args)),
          timeout_ms_(timeout_ms > 5 ? timeout_ms : 5) {
#ifndef _WIN32
        ::signal(SIGPIPE, SIG_IGN);
#endif
    }

    ~TcbProcessClient() { close_child(); }

    TcbProcessClient(const TcbProcessClient&) = delete;
    TcbProcessClient& operator=(const TcbProcessClient&) = delete;

    int respawn_count() const noexcept { return respawn_count_; }

#ifdef _WIN32
    DWORD child_pid() const noexcept { return pid_; }
#else
    pid_t child_pid() const noexcept { return pid_; }
#endif

    Verdict send_raw_bytes(const void* data, std::size_t len, int override_timeout_ms = -1) {
        const auto t0 = std::chrono::steady_clock::now();
        const int budget_ms = override_timeout_ms > 0 ? override_timeout_ms : timeout_ms_;
        const auto hdr = encode_hex_header(len);
        if (!hdr) {
            return {false, "REJECTED|cpp_client|frame_too_large", 0.0, false};
        }

        bool recovered = false;
        if (!ensure_alive(recovered)) {
            return {false, "REJECTED|cpp_client|spawn_failed", elapsed_us(t0), recovered};
        }

        const auto deadline = t0 + std::chrono::milliseconds(budget_ms);
        if (!write_exact(reinterpret_cast<const std::uint8_t*>(hdr->data()), kHeaderBytes, deadline) ||
            (len > 0 && !write_exact(static_cast<const std::uint8_t*>(data), len, deadline))) {
            close_child();
            return {false, "REJECTED|cpp_client|ipc_write_fail_closed", elapsed_us(t0), recovered};
        }

        std::array<char, kHeaderBytes> resp_hdr{};
        const int hdr_rc = read_exact(reinterpret_cast<std::uint8_t*>(resp_hdr.data()), kHeaderBytes, deadline);
        if (hdr_rc == -2) {
            close_child();
            return {false, "REJECTED|cpp_client|tcb_timeout_fail_closed", elapsed_us(t0), recovered};
        }
        if (hdr_rc != 0) {
            close_child();
            return {false, "REJECTED|cpp_client|tcb_eof_crash_fail_closed", elapsed_us(t0), recovered};
        }

        const auto resp_len = parse_hex_header(std::string_view(resp_hdr.data(), kHeaderBytes));
        if (!resp_len) {
            close_child();
            return {false, "REJECTED|cpp_client|bad_resp_header", elapsed_us(t0), recovered};
        }

        std::string resp(*resp_len, '\0');
        if (*resp_len > 0) {
            const int body_rc = read_exact(reinterpret_cast<std::uint8_t*>(resp.data()), *resp_len, deadline);
            if (body_rc == -2) {
                close_child();
                return {false, "REJECTED|cpp_client|tcb_timeout_fail_closed", elapsed_us(t0), recovered};
            }
            if (body_rc != 0) {
                close_child();
                return {false, "REJECTED|cpp_client|tcb_eof_crash_fail_closed", elapsed_us(t0), recovered};
            }
        }

        const bool ok = resp.rfind("VERIFIED|", 0) == 0;
        return {ok, std::move(resp), elapsed_us(t0), recovered};
    }

    Verdict check(std::string_view req, int override_timeout_ms = -1) {
        return send_raw_bytes(req.data(), req.size(), override_timeout_ms);
    }

    bool ping(int override_timeout_ms = -1) {
        auto v = check("ping", override_timeout_ms);
        return v.raw_response.rfind("PONG|", 0) == 0;
    }

    void close_child() {
#ifdef _WIN32
        if (write_h_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(write_h_);
            write_h_ = INVALID_HANDLE_VALUE;
        }
        if (read_h_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(read_h_);
            read_h_ = INVALID_HANDLE_VALUE;
        }
        if (proc_h_ != nullptr) {
            if (::WaitForSingleObject(proc_h_, 0) == WAIT_TIMEOUT) {
                ::TerminateProcess(proc_h_, 1);
                ::WaitForSingleObject(proc_h_, 1000);
            }
            ::CloseHandle(proc_h_);
            proc_h_ = nullptr;
            pid_ = 0;
        }
#else
        if (write_fd_ >= 0) {
            ::close(write_fd_);
            write_fd_ = -1;
        }
        if (read_fd_ >= 0) {
            ::close(read_fd_);
            read_fd_ = -1;
        }
        if (pid_ > 0) {
            int status = 0;
            if (::waitpid(pid_, &status, WNOHANG) == 0) {
                ::kill(pid_, SIGKILL);
                ::waitpid(pid_, &status, 0);
            }
            pid_ = -1;
        }
#endif
    }

private:
    static double elapsed_us(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    static int remaining_ms(std::chrono::steady_clock::time_point deadline) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        return rem > 0 ? static_cast<int>(rem) : 0;
    }

#ifdef _WIN32
    static std::string quote_win_arg(const std::string& arg) {
        if (arg.find_first_of(" \t\"") == std::string::npos) return arg;
        std::string out = "\"";
        for (char c : arg) {
            if (c == '"') out += "\\\"";
            else out += c;
        }
        out += "\"";
        return out;
    }

    bool ensure_alive(bool& recovered) {
        if (proc_h_ != nullptr) {
            if (::WaitForSingleObject(proc_h_, 0) == WAIT_TIMEOUT) return true;
            close_child();
            ++respawn_count_;
            recovered = true;
        }
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE in_r = INVALID_HANDLE_VALUE, in_w = INVALID_HANDLE_VALUE;
        HANDLE out_r = INVALID_HANDLE_VALUE, out_w = INVALID_HANDLE_VALUE;
        if (!::CreatePipe(&in_r, &in_w, &sa, 0)) return false;
        if (!::CreatePipe(&out_r, &out_w, &sa, 0)) {
            ::CloseHandle(in_r); ::CloseHandle(in_w);
            return false;
        }
        ::SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = in_r;
        si.hStdOutput = out_w;
        si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi{};

        std::string cmd = quote_win_arg(binary_path_);
        for (const auto& a : extra_args_) {
            cmd += " ";
            cmd += quote_win_arg(a);
        }
        std::vector<char> cmd_buf(cmd.begin(), cmd.end());
        cmd_buf.push_back('\0');
        const BOOL ok = ::CreateProcessA(
            nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        ::CloseHandle(in_r);
        ::CloseHandle(out_w);
        if (!ok) {
            ::CloseHandle(in_w);
            ::CloseHandle(out_r);
            return false;
        }
        ::CloseHandle(pi.hThread);
        proc_h_ = pi.hProcess;
        pid_ = pi.dwProcessId;
        write_h_ = in_w;
        read_h_ = out_r;
        return true;
    }

    bool write_exact(const std::uint8_t* buf, std::size_t n,
                     std::chrono::steady_clock::time_point /*deadline*/) {
        std::size_t off = 0;
        while (off < n) {
            DWORD written = 0;
            if (!::WriteFile(write_h_, buf + off, static_cast<DWORD>(n - off), &written, nullptr) || written == 0) {
                return false;
            }
            off += static_cast<std::size_t>(written);
        }
        return true;
    }

    int read_exact(std::uint8_t* buf, std::size_t n,
                   std::chrono::steady_clock::time_point deadline) {
        std::size_t off = 0;
        while (off < n) {
            DWORD avail = 0;
            if (!::PeekNamedPipe(read_h_, nullptr, 0, nullptr, &avail, nullptr)) {
                return -1;
            }
            if (avail == 0) {
                if (::WaitForSingleObject(proc_h_, 0) != WAIT_TIMEOUT) {
                    // Process exited: check once more for buffered trailing bytes.
                    if (!::PeekNamedPipe(read_h_, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) {
                        return -1;
                    }
                } else {
                    if (remaining_ms(deadline) <= 0) return -2;
                    ::Sleep(1);
                    continue;
                }
            }
            DWORD got = 0;
            const DWORD want = static_cast<DWORD>((n - off) < avail ? (n - off) : avail);
            if (!::ReadFile(read_h_, buf + off, want, &got, nullptr) || got == 0) {
                return -1;
            }
            off += static_cast<std::size_t>(got);
        }
        return 0;
    }
#else
    bool ensure_alive(bool& recovered) {
        if (pid_ > 0) {
            int status = 0;
            if (::waitpid(pid_, &status, WNOHANG) == 0) return true;
            close_child();
            ++respawn_count_;
            recovered = true;
        }
        int in_pipe[2]{-1, -1};
        int out_pipe[2]{-1, -1};
        if (::pipe(in_pipe) != 0) return false;
        if (::pipe(out_pipe) != 0) {
            ::close(in_pipe[0]); ::close(in_pipe[1]);
            return false;
        }

        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(in_pipe[0]); ::close(in_pipe[1]);
            ::close(out_pipe[0]); ::close(out_pipe[1]);
            return false;
        }
        if (pid == 0) {
            ::dup2(in_pipe[0], STDIN_FILENO);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::close(in_pipe[0]); ::close(in_pipe[1]);
            ::close(out_pipe[0]); ::close(out_pipe[1]);
            std::vector<char*> argv;
            argv.push_back(const_cast<char*>(binary_path_.c_str()));
            for (auto& a : extra_args_) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            ::execv(binary_path_.c_str(), argv.data());
            ::_exit(127);
        }

        ::close(in_pipe[0]);
        ::close(out_pipe[1]);
        pid_ = pid;
        write_fd_ = in_pipe[1];
        read_fd_ = out_pipe[0];
        return true;
    }

    bool write_exact(const std::uint8_t* buf, std::size_t n,
                     std::chrono::steady_clock::time_point deadline) {
        std::size_t off = 0;
        while (off < n) {
            struct pollfd pfd{write_fd_, POLLOUT, 0};
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return false;
            const int pr = ::poll(&pfd, 1, rem);
            if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
            const ssize_t w = ::write(write_fd_, buf + off, n - off);
            if (w <= 0) return false;
            off += static_cast<std::size_t>(w);
        }
        return true;
    }

    int read_exact(std::uint8_t* buf, std::size_t n,
                   std::chrono::steady_clock::time_point deadline) {
        std::size_t off = 0;
        while (off < n) {
            struct pollfd pfd{read_fd_, POLLIN, 0};
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return -2;
            const int pr = ::poll(&pfd, 1, rem);
            if (pr == 0) return -2;
            if (pr < 0) return -1;
            const ssize_t r = ::read(read_fd_, buf + off, n - off);
            if (r <= 0) return -1;
            off += static_cast<std::size_t>(r);
        }
        return 0;
    }
#endif

    std::string binary_path_;
    std::vector<std::string> extra_args_;
    int timeout_ms_;
    int respawn_count_{0};

#ifdef _WIN32
    HANDLE proc_h_{nullptr};
    HANDLE write_h_{INVALID_HANDLE_VALUE};
    HANDLE read_h_{INVALID_HANDLE_VALUE};
    DWORD pid_{0};
#else
    pid_t pid_{-1};
    int write_fd_{-1};
    int read_fd_{-1};
#endif
};

}  // namespace proofline::tcb
