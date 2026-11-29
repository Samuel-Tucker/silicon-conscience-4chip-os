// Moonshot 1+2 Polite TCP Burst Server for Graphcore GC-C2 IPU 1 (dev=1 ONLY!)
// 1,011,712-Fact Pure-SRAM BinCAM (192.97 MiB, 211 us scan, 26.7 us live patch)
// Hard wall-clock auto-exit watchdog (<= 90s default) so IPU 1 is ALWAYS politely shared via cardlock.sh!
// GCC 15 RULE: <algorithm> and <cstdint> MUST come BEFORE <poplar/DeviceManager.hpp>!
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>
#include <poplar/DeviceManager.hpp>
#include <poplar/Engine.hpp>
#include <poplar/Executable.hpp>

using namespace poplar;

static constexpr uint32_t N_TILES        = 1216u;
static constexpr uint32_t SLOTS_PER_TILE = 832u;
static constexpr uint32_t N_TOTAL        = N_TILES * SLOTS_PER_TILE; // 1,011,712
static constexpr uint32_t WORDS_PER_FACT = 50u;
static constexpr uint32_t PART_U32       = 12u;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

struct BankHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_tiles;
    uint32_t slots_per_tile;
    uint32_t words_per_fact;
    uint32_t n_real;
    uint32_t n_distractors;
    uint64_t seed;
    uint32_t svd_rank;
    uint32_t reserved[5];
};

static bool recv_all(int fd, void *buf, size_t n, int timeout_ms = 5000) {
    uint8_t *p = reinterpret_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr <= 0) return false;
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static bool send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += (size_t)w;
    }
    return true;
}

int main(int argc, char **argv) {
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::signal(SIGPIPE, SIG_IGN);

    const unsigned dev_id   = (argc > 1) ? (unsigned)std::atoi(argv[1]) : 1u;
    const int port          = (argc > 2) ? std::atoi(argv[2]) : 8762;
    const double max_secs   = (argc > 3) ? std::min(110.0, std::atof(argv[3])) : 85.0;
    const std::string popef = (argc > 4) ? argv[4] : "c2_bincam_1m_d1.popef";
    const std::string bankp = (argc > 5) ? argv[5] : "bincam_1m_bank.bin";

    if (dev_id != 1u) {
        std::fprintf(stderr, "REFUSED: ONLY dev=1 (IPU 1) is allowed, got %u\n", dev_id);
        return 2;
    }

    auto t_boot0 = std::chrono::steady_clock::now();

    BankHeader hdr{};
    std::vector<uint32_t> bank((size_t)N_TOTAL * WORDS_PER_FACT);
    {
        std::ifstream ifs(bankp, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: cannot open %s\n", bankp.c_str()); return 3; }
        ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (std::memcmp(hdr.magic, "BC1M200B", 8) != 0 || hdr.n_tiles != N_TILES ||
            hdr.slots_per_tile != SLOTS_PER_TILE || hdr.words_per_fact != WORDS_PER_FACT) {
            std::fprintf(stderr, "ERROR: bad bank header\n"); return 4;
        }
        ifs.read(reinterpret_cast<char *>(bank.data()), bank.size() * sizeof(uint32_t));
        if (!ifs) { std::fprintf(stderr, "ERROR: truncated bank\n"); return 5; }
    }

    auto mgr = DeviceManager::createDeviceManager();
    auto dev = mgr.getDevice(dev_id);
    if (!dev.attach()) {
        std::fprintf(stderr, "ERROR: failed to attach IPU %u\n", dev_id);
        return 10;
    }
    std::ifstream efs(popef, std::ios::binary);
    if (!efs) { std::fprintf(stderr, "ERROR: cannot open %s\n", popef.c_str()); return 11; }
    auto exe = Executable::deserialize(efs);
    Engine eng(std::move(exe));
    eng.load(dev);

    uint32_t q_buf[48] = {};
    uint32_t patch_buf[52] = {};
    uint32_t out_buf[PART_U32] = {};

    eng.connectStream("h_facts", bank.data(), bank.data() + bank.size());
    eng.connectStream("h_query", q_buf, q_buf + 48u);
    eng.connectStream("h_patch", patch_buf, patch_buf + 52u);
    eng.connectStream("d_out",   out_buf, out_buf + PART_U32);

    auto t_up0 = std::chrono::steady_clock::now();
    eng.run(0); // load 1,011,712 facts into SRAM
    double upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 12; }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::perror("bind"); ::close(srv); return 13;
    }
    if (::listen(srv, 16) < 0) {
        std::perror("listen"); ::close(srv); return 14;
    }

    std::printf("C2_1M_BURST_READY dev=%u port=%d n_total=%u upload_ms=%.2f max_secs=%.1f\n",
                dev_id, port, N_TOTAL, upload_ms, max_secs);
    std::fflush(stdout);

    uint32_t q_count = 0, p_count = 0;
    bool quit_req = false;

    while (!g_stop && !quit_req) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
        if (elapsed >= max_secs) {
            std::printf("C2_1M_BURST_TIMEOUT elapsed=%.2fs q=%u p=%u\n", elapsed, q_count, p_count);
            break;
        }
        int rem_ms = std::max(50, std::min(500, (int)((max_secs - elapsed) * 1000.0)));
        struct pollfd pfd{srv, POLLIN, 0};
        int pr = ::poll(&pfd, 1, rem_ms);
        if (pr <= 0) continue;

        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        int nd = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));

        // Keep-alive loop per TCP client (poll 250ms to check watchdog without dropping idle clients!)
        while (!g_stop && !quit_req) {
            double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
            if (el2 >= max_secs) break;
            struct pollfd cpfd{cli, POLLIN, 0};
            int cpr = ::poll(&cpfd, 1, 250);
            if (cpr == 0) continue; // client still connected, just idle between L2 calls!
            if (cpr < 0) break;
            uint32_t op = 0;
            if (!recv_all(cli, &op, sizeof(op), 2000)) break;

            if (op == 1u) {
                // QUERY: 48 x uint32 -> reply 12 x uint32 + float64 ipu_us
                if (!recv_all(cli, q_buf, 48u * sizeof(uint32_t), 2000)) break;
                auto t0 = std::chrono::steady_clock::now();
                eng.run(1);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                ++q_count;
                uint8_t rep[PART_U32 * 4u + 8u];
                std::memcpy(rep, out_buf, PART_U32 * 4u);
                std::memcpy(rep + PART_U32 * 4u, &us, 8u);
                if (!send_all(cli, rep, sizeof(rep))) break;
            } else if (op == 2u) {
                // PATCH: uint32 gid + 50 x uint32 -> reply uint32 ok + float64 patch_us
                uint32_t gid = 0;
                if (!recv_all(cli, &gid, sizeof(gid), 2000)) break;
                if (!recv_all(cli, &patch_buf[2], WORDS_PER_FACT * sizeof(uint32_t), 2000)) break;
                uint32_t ok = (gid < N_TOTAL) ? 1u : 0u;
                double us = 0.0;
                if (ok) {
                    patch_buf[0] = gid % N_TILES;
                    patch_buf[1] = gid / N_TILES;
                    auto t0 = std::chrono::steady_clock::now();
                    eng.run(2);
                    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    ++p_count;
                }
                uint8_t rep[12];
                std::memcpy(rep, &ok, 4u);
                std::memcpy(rep + 4u, &us, 8u);
                if (!send_all(cli, rep, sizeof(rep))) break;
            } else if (op == 3u) {
                // HEALTH: dev_id, n_total, q_count, p_count, upload_ms, elapsed_s
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
                uint8_t rep[32];
                uint32_t hdr4[4] = {dev_id, N_TOTAL, q_count, p_count};
                std::memcpy(rep, hdr4, 16u);
                std::memcpy(rep + 16u, &upload_ms, 8u);
                std::memcpy(rep + 24u, &el, 8u);
                if (!send_all(cli, rep, sizeof(rep))) break;
            } else if (op == 4u) {
                // QUIT cleanly
                uint32_t ack = 1u;
                send_all(cli, &ack, sizeof(ack));
                quit_req = true;
                break;
            } else {
                break;
            }
        }
        ::close(cli);
    }

    ::close(srv);
    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot0).count();
    std::printf("C2_1M_BURST_DONE elapsed=%.2fs q_count=%u p_count=%u\n", total_s, q_count, p_count);
    std::fflush(stdout);
    return 0;
}
