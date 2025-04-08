//===- bolt/Passes/Aligner.cpp - Alignment Pass -----------------*- C++ -*-===//
#include "bolt/Passes/Aligner.h"
#include "bolt/Core/BinaryContext.h"
#include "bolt/Core/BinaryFunction.h"
#include "bolt/Core/ParallelUtilities.h"
#include "bolt/Utils/CommandLineOpts.h"
#include "bolt/Utils/Utils.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <deque>
#include <limits>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <system_error>
#include <vector>

#define DEBUG_TYPE "bolt-aligner"

namespace opts {
extern cl::OptionCategory BoltOptCategory;

static cl::opt<std::string> AlignmentStrategy(
    "align-strategy",
    cl::desc("Choose alignment strategy: 'legacy' (default) or 'path-based'"),
    cl::init("legacy"),
    cl::cat(BoltOptCategory));

static cl::opt<uint64_t> PaddingBudget(
    "padding-budget",
    cl::desc("Maximum padding bytes for alignment (0 for unlimited, path-based only)"),
    cl::init(0),
    cl::cat(BoltOptCategory));

static cl::opt<unsigned> BlockAlignment(
    "block-alignment",
    cl::desc("boundary to use for alignment of basic blocks"),
    cl::init(16),
    cl::ZeroOrMore,
    cl::cat(BoltOptCategory));

static cl::opt<unsigned> AlignBlocksThreshold(
    "align-blocks-threshold",
    cl::desc("align only blocks with frequency larger than containing function "
             "execution frequency specified in percent."),
    cl::init(800),
    cl::cat(BoltOptCategory));
}

namespace llvm {
namespace bolt {

static sys::RWMutex AlignHistogramMtx;  // 用于保护 AlignHistogram

void AlignerPass::alignBlocks(BinaryFunction &Function, const MCCodeEmitter *Emitter) {
  if (!Function.hasValidProfile() || !Function.isSimple())
    return;

  const BinaryContext &BC = Function.getBinaryContext();
  const uint64_t FuncCount = std::max<uint64_t>(1, Function.getKnownExecutionCount());

  for (BinaryBasicBlock *BB : Function.getLayout().blocks()) {
    uint64_t Count = BB->getKnownExecutionCount();
    if (Count <= FuncCount * opts::AlignBlocksThreshold / 100)
      continue;

    uint64_t BlockSize = BC.computeCodeSize(BB->begin(), BB->end(), Emitter);
    uint64_t Padding = opts::BlockAlignment - (BlockSize % opts::BlockAlignment);
    if (Padding == opts::BlockAlignment) Padding = 0;

    BB->setAlignment(opts::BlockAlignment);
    BB->setAlignmentMaxBytes(Padding);
    AlignedBlocksCount += Count;

    std::unique_lock<sys::RWMutex> Lock(AlignHistogramMtx);
    if (AlignHistogram.size() <= Padding)
      AlignHistogram.resize(Padding + 1);
    AlignHistogram[Padding]++;
  }
}

uint64_t AlignerPass::computePathHeat(const std::vector<BinaryBasicBlock *> &Path,
                                      BinaryFunction &Function) {
  if (Path.empty()) return 0;

  uint64_t MinHeat = std::numeric_limits<uint64_t>::max();
  for (const BinaryBasicBlock *BB : Path) {
    uint64_t Count = BB->getKnownExecutionCount();
    MinHeat = std::min(MinHeat, Count);
  }

  if (MinHeat == 0 && CG) {
    // 在 CallGraph 中查找对应的 NodeId
    CallGraph::NodeId FuncId = CallGraph::InvalidId;
    for (CallGraph::NodeId Id = 0; Id < CG->numNodes(); ++Id) {
      if (CG->getNode(Id).size() == Function.getSize()) {  // 假设通过大小匹配
        FuncId = Id;
        break;
      }
    }
    if (FuncId != CallGraph::InvalidId) {
      uint64_t FuncSamples = CG->samples(FuncId);
      MinHeat = FuncSamples / std::max<size_t>(1, Path.size() * 10);
    }
  }

  return MinHeat;
}

void AlignerPass::alignPath(BinaryFunction &Function,
                            const std::vector<BinaryBasicBlock *> &Path,
                            const MCCodeEmitter *Emitter,
                            uint64_t CacheLineSize, uint64_t FetchWidth) {
  if (!Function.hasValidProfile() || Path.empty()) return;

  const BinaryContext &BC = Function.getBinaryContext();
  uint64_t PathHeat = computePathHeat(Path, Function);
  uint64_t FuncAvgHeat = Function.getKnownExecutionCount() /
                        std::max<size_t>(1, std::distance(Function.getLayout().blocks().begin(),
                                                          Function.getLayout().blocks().end()));

  uint64_t AlignBoundary;
  if (PathHeat > 2 * FuncAvgHeat) {
    AlignBoundary = CacheLineSize;
  } else if (PathHeat > FuncAvgHeat / 2) {
    AlignBoundary = FetchWidth;
  } else {
    return;
  }

  uint64_t TotalPaddingBytes = 0;
  for (BinaryBasicBlock *BB : Path) {
    uint64_t BlockSize = BC.computeCodeSize(BB->begin(), BB->end(), Emitter);
    uint64_t Padding = AlignBoundary - (BlockSize % AlignBoundary);
    if (Padding == AlignBoundary) Padding = 0;

    if (TotalPaddingBytes + Padding <= PaddingBudget || PaddingBudget == 0) {
      BB->setAlignment(AlignBoundary);
      BB->setAlignmentMaxBytes(Padding);
      TotalPaddingBytes += Padding;
      AlignedBlocksCount += BB->getKnownExecutionCount();

      std::unique_lock<sys::RWMutex> Lock(AlignHistogramMtx);
      if (AlignHistogram.size() <= Padding)
        AlignHistogram.resize(Padding + 1);
      AlignHistogram[Padding]++;
    }
  }

  PathAlignHistogram.push_back({AlignBoundary, PathHeat});
}

Error AlignerPass::runOnFunctions(BinaryContext &BC) {
  if (!BC.HasRelocations)
    return Error::success();

  // 解析对齐策略
  if (opts::AlignmentStrategy == "path-based") {
    Strategy = PathBased;
  } else if (opts::AlignmentStrategy == "legacy") {
    Strategy = Legacy;
  } else {
    return createStringError(std::errc::invalid_argument,
                             "Unknown alignment strategy: %s",
                             opts::AlignmentStrategy.c_str());
  }

  // 使用默认值替代 BinaryContext 中不存在的 getCacheLineSize 和 getFetchWidth
  const uint64_t CacheLineSize = 64;
  const uint64_t FetchWidth = 16;

  AlignedBlocksCount = 0;
  AlignHistogram.clear();
  AlignHistogram.resize(opts::BlockAlignment);
  PathAlignHistogram.clear();

  ParallelUtilities::WorkFuncTy WorkFun = [&](BinaryFunction &BF) {
    BinaryContext::IndependentCodeEmitter Emitter = BC.createIndependentMCCodeEmitter();
    if (!BF.hasValidProfile() || !BF.isSimple()) return;

    if (Strategy == Legacy) {
      alignBlocks(BF, Emitter.MCE.get());
    } else { // PathBased
      std::vector<std::vector<BinaryBasicBlock *>> Paths;
      std::set<BinaryBasicBlock *> Visited;
      std::vector<BinaryBasicBlock *> CurrentPath;

      auto DFS = [&](auto &Self, BinaryBasicBlock *BB) -> void {
        if (Visited.count(BB)) return;
        Visited.insert(BB);
        CurrentPath.push_back(BB);

        if (BB->succ_size() == 0) {
          Paths.push_back(CurrentPath);
        } else {
          for (BinaryBasicBlock *Succ : BB->successors()) {
            Self(Self, Succ);
          }
        }

        Visited.erase(BB);
        CurrentPath.pop_back();
      };

      DFS(DFS, *BF.getLayout().blocks().begin());

      struct PathInfo {
        std::vector<BinaryBasicBlock *> Blocks;
        uint64_t Heat;
        double Score;
      };
      std::vector<PathInfo> PathScores;

      CallGraph::NodeId FuncId = CallGraph::InvalidId;
      uint64_t FuncSamples = 0;
      if (CG) {
        for (CallGraph::NodeId Id = 0; Id < CG->numNodes(); ++Id) {
          if (CG->getNode(Id).size() == BF.getSize()) {  // 假设通过大小匹配
            FuncId = Id;
            FuncSamples = CG->samples(FuncId);
            break;
          }
        }
      }

      for (const auto &Path : Paths) {
        uint64_t Heat = computePathHeat(Path, BF);
        uint64_t PathSize = 0;
        for (auto *BB : Path) {
          PathSize += BC.computeCodeSize(BB->begin(), BB->end(), Emitter.MCE.get());
        }
        double Score = (Heat * 0.05) / std::max<uint64_t>(1, PathSize / CacheLineSize);
        if (FuncSamples > 0 && Heat > FuncSamples) Heat = FuncSamples;
        PathScores.push_back({Path, Heat, Score});
      }
      std::sort(PathScores.begin(), PathScores.end(),
                [](const PathInfo &A, const PathInfo &B) { return A.Score > B.Score; });

      for (const auto &PI : PathScores) {
        alignPath(BF, PI.Blocks, Emitter.MCE.get(), CacheLineSize, FetchWidth);
      }

      // 对未对齐的块设置默认对齐
      for (BinaryBasicBlock *BB : BF.getLayout().blocks()) {
        if (BB->getAlignment() == 0) {
          BB->setAlignment(4);
          BB->setAlignmentMaxBytes(0);
        }
      }
    }
  };

  ParallelUtilities::runOnEachFunction(
      BC, ParallelUtilities::SchedulingPolicy::SP_TRIVIAL, WorkFun,
      ParallelUtilities::PredicateTy(nullptr), "AlignerPass");

  LLVM_DEBUG(
    dbgs() << "BOLT-DEBUG: Alignment strategy: " << opts::AlignmentStrategy << "\n";
    dbgs() << "Aligned blocks execution count: " << AlignedBlocksCount << "\n";
    dbgs() << "AlignHistogram (bytes used):\n";
    {
      std::shared_lock<sys::RWMutex> Lock(AlignHistogramMtx);
      for (size_t I = 0; I < AlignHistogram.size(); ++I) {
        if (AlignHistogram[I])
          dbgs() << "  " << I << " : " << AlignHistogram[I] << "\n";
      }
    }
    if (Strategy == PathBased) {
      dbgs() << "Path-based alignment stats:\n";
      for (const auto &[Boundary, Heat] : PathAlignHistogram) {
        dbgs() << "  Boundary: " << Boundary << ", Heat: " << Heat << "\n";
      }
      if (CG) dbgs() << "CallGraph density: " << CG->density() << "\n";
    }
  );

  return Error::success();
}

} // namespace bolt
} // namespace llvm
