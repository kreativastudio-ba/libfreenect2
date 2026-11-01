// Stress test for AsyncPacketProcessor, driven the way the stream parsers drive it:
//   if (ready()) { process(pkt); allocateBuffer(pkt); }
// Detects (1) a parser-side deadlock in allocateBuffer() and (2) a hang in the destructor.
#include <libfreenect2/async_packet_processor.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <string>

using namespace libfreenect2;
struct Pkt { Buffer *memory; };
static std::atomic<long> processed, submitted, phase_progress;
struct Proc : PacketProcessor<Pkt> { void process(const Pkt &) { processed++; } };

static void watchdog(const char *what)
{
  long last = -1;
  for (;;) {
    std::this_thread::sleep_for(std::chrono::seconds(3));
    long now = phase_progress.load();
    if (now == last) {
      fprintf(stderr, "HANG in %s: no progress for 3 s (submitted=%ld processed=%ld)\n", what, submitted.load(), processed.load());
      _Exit(2);
    }
    last = now;
  }
}

int main(int argc, char **argv)
{
  const char *mode = argc > 1 ? argv[1] : "parser";
  long n = argc > 2 ? atol(argv[2]) : 200000;
  std::thread(watchdog, mode).detach();
  if (std::string(mode) == "parser") {
    Proc p;
    AsyncPacketProcessor<Pkt> async(&p);
    Pkt pkt; async.allocateBuffer(pkt, 16);
    for (long i = 0; i < n; i++, phase_progress++)
      if (async.ready()) { async.process(pkt); submitted++; async.allocateBuffer(pkt, 16); }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fprintf(stderr, "parser: %ld iterations, submitted=%ld processed=%ld lost=%ld\n", n, submitted.load(), processed.load(), submitted.load() - processed.load());
    async.releaseBuffer(pkt);
    if (submitted.load() != processed.load()) return 1;  // a packet handed over but never processed
  } else {
    Proc p;
    for (long i = 0; i < n; i++, phase_progress++) {
      AsyncPacketProcessor<Pkt> *a = new AsyncPacketProcessor<Pkt>(&p);
      delete a;
    }
    fprintf(stderr, "shutdown: %ld create/destroy cycles completed\n", n);
  }
  return 0;
}
