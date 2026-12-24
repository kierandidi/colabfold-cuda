// nvcc -std=c++17 -O2 -Iaf3/src tests/serve_job_failure_test.cu -lcublas -lcublasLt -o /tmp/serve_job_failure_test && /tmp/serve_job_failure_test
// Verify that per-job failures inside --serve (openOut on unwritable path, AsyncTap writer thread failure)
// fail only that job with exit code 1, unwind cleanly, and keep the server alive for subsequent jobs.
#include "common.cuh"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string waitDone(const fs::path& p, int timeoutMs = 10000) {
  auto t0 = std::chrono::steady_clock::now();
  while (!fs::exists(p)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    assert(ms < timeoutMs && "timed out waiting for .done (did the server die on the previous job?)");
  }
  std::ifstream in(p);
  std::string line;
  std::getline(in, line);
  return line;
}

static void submitJob(const fs::path& dir, const std::string& id, const std::string& body) {
  fs::path tmp = dir / (id + ".job.tmp");
  fs::path dst = dir / (id + ".job");
  { std::ofstream out(tmp); out << body; }
  fs::rename(tmp, dst);
}

int main() {
  fs::path dir = fs::temp_directory_path() / "lf_serve_job_failure_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  std::vector<std::string> ran;
  std::thread srv([&] {
    serveJobs(dir.string(), "test", [&](const std::string& input, const std::vector<std::string>&) -> int {
      ran.push_back(input);
      if (input == "bad-out") {
        FILE* f = openOut((dir / "no_such_subdir" / "out.pdb").string(), "w");
        fclose(f);
        return 0;
      }
      if (input == "bad-tap") {
        float* dev = dalloc(16);
        struct Guard { float* p; ~Guard() { cudaFree(p); } } g{dev};
        TAP().reserve(2, 64);
        bool ok = TAP().offer({{dev, 64}}, [&](const char*, const std::vector<size_t>&) {
          FILE* f = openOut((dir / "no_such_subdir" / "frame.pdb").string(), "w");
          fclose(f);
        });
        assert(ok);
        TAP().drain();
        return 0;
      }
      if (input == "good-job") {
        FILE* f = openOut((dir / "ok.txt").string(), "w");
        fprintf(f, "ok\n");
        fclose(f);
        return 0;
      }
      return 1;
    });
  });

  // Job 1: openOut fails inside --serve -> must fail with 1, NOT kill server.
  submitJob(dir, "01", "bad-out\n");
  assert(waitDone(dir / "01.done") == "1");

  // Job 2: AsyncTap writer thread fails -> drain() rethrows JobFailure -> fails with 1, NOT terminate()/exit().
  submitJob(dir, "02", "bad-tap\n");
  assert(waitDone(dir / "02.done") == "1");

  // Job 3: normal job runs after both failures on the SAME resident server!
  submitJob(dir, "03", "good-job\n");
  assert(waitDone(dir / "03.done") == "0");
  assert(fs::exists(dir / "ok.txt"));

  submitJob(dir, "04", "quit\n");
  srv.join();

  assert(ran.size() == 3);
  assert(ran[0] == "bad-out" && ran[1] == "bad-tap" && ran[2] == "good-job");
  fs::remove_all(dir, ec);
  std::printf("serve_job_failure_test: ok\n");
  return 0;
}
