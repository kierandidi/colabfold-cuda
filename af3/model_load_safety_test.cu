// nvcc -std=c++17 -O2 -Iaf3/src af3/model_load_safety_test.cu -lcublas -lcublasLt -o /tmp/model_load_safety_test && /tmp/model_load_safety_test
// Verify Model::load / tryLoad bounds, overflow checks, fd/index rollback, and safe Model::unload.
#include "common.cuh"
#include <cassert>
#include <climits>
#include <cstdio>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static int countOpenFds() {
  int n = 0;
  if (DIR* d = opendir("/proc/self/fd")) {
    while (dirent* e = readdir(d))
      if (e->d_name[0] != '.') ++n;
    closedir(d);
  }
  return n;
}

static void writeDir(const fs::path& dir, const std::string& idxText, size_t binBytes) {
  fs::create_directories(dir);
  {
    std::ofstream out(dir / "model.idx");
    out << idxText;
  }
  {
    std::ofstream out(dir / "model.bin", std::ios::binary);
    std::vector<char> zeros(binBytes, 0);
    if (!zeros.empty()) out.write(zeros.data(), (std::streamsize)zeros.size());
  }
}

static int runLoadInChild(const fs::path& baseDir, const fs::path& testDir) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    Model m;
    if (!baseDir.empty()) m.load(baseDir.string());
    m.load(testDir.string());
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

int main() {
  fs::path root = fs::temp_directory_path() / "lf_model_load_safety_test";
  std::error_code ec;
  fs::remove_all(root, ec);

  // Valid base segment (16 float32 words = 64 bytes).
  fs::path good = root / "good";
  writeDir(good, "m meta/n 4\nt a 0 4\nt b 4 4\n", 64);

  // 1. Overflow in (offset + length) * 4: previously wrapped 64-bit size_t to 16 <= 64 and succeeded!
  fs::path overflow = root / "overflow";
  writeDir(overflow, "t wrap 4611686018427387900 8\n", 64);
  assert(runLoadInChild("", overflow) == 1);

  // 2. Truncated model.bin (length exceeds file size).
  fs::path trunc = root / "trunc";
  writeDir(trunc, "t big 0 100\n", 16);
  assert(runLoadInChild("", trunc) == 1);

  // 3. Overlapping tensors.
  fs::path overlap = root / "overlap";
  writeDir(overlap, "t x 0 4\nt y 2 4\n", 64);
  assert(runLoadInChild("", overlap) == 1);

  // 4. Duplicate key across directories.
  fs::path dup = root / "dup";
  writeDir(dup, "t a 0 4\n", 64);
  assert(runLoadInChild(good, dup) == 1);

  // 5. Missing model.bin.
  fs::path nobin = root / "nobin";
  fs::create_directories(nobin);
  { std::ofstream out(nobin / "model.idx"); out << "t orphan 0 4\n"; }

  // 6. Malformed model.idx line.
  fs::path malformed = root / "malformed";
  writeDir(malformed, "t broken_only_name\n", 64);

  // Verify in-process tryLoad leaves M.index, M.segs, and open fd count completely clean after every failure.
  Model m;
  std::string err;
  assert(m.tryLoad(good.string(), err));
  assert(m.segs.size() == 1 && m.index.size() == 3);
  const int fdsBefore = countOpenFds();

  for (const fs::path& bad : {overflow, trunc, overlap, dup, nobin, malformed}) {
    err.clear();
    assert(!m.tryLoad(bad.string(), err));
    assert(!err.empty());
    assert(m.segs.size() == 1);
    assert(m.index.size() == 3);
    assert(m.index.count("a") && m.index.count("b") && m.index.count("meta/n"));
    assert(countOpenFds() == fdsBefore);
  }

  // 7. Safe Model::unload: out-of-range seg is a no-op, valid seg shrinks segs and closes fd.
  assert(m.unload(-1).empty());
  assert(m.unload(5).empty());
  assert(m.segs.size() == 1);

  auto dropped = m.unload(0);
  assert(dropped.size() == 3);
  assert(m.segs.empty());
  assert(m.index.empty());
  assert(countOpenFds() == fdsBefore - 1);

  fs::remove_all(root, ec);
  std::printf("model_load_safety_test: ok\n");
  return 0;
}
