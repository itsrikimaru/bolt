//===- bolt/Passes/Aligner.h - Pass for optimal code alignment --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//===- bolt/Passes/Aligner.h - Alignment Pass -----------------*- C++ -*-===//
#ifndef BOLT_PASSES_ALIGNER_H
#define BOLT_PASSES_ALIGNER_H

#include "bolt/Passes/BinaryPasses.h"
#include "bolt/Core/BinaryContext.h"
#include "bolt/Core/BinaryFunction.h"
#include "bolt/Core/CallGraph.h"
#include "llvm/MC/MCCodeEmitter.h"
#include <vector>

namespace llvm {
namespace bolt {

class AlignerPass : public BinaryFunctionPass {
public:
  enum AlignmentStrategy {
    Legacy,
    PathBased
  };

private:
  CallGraph *CG;  // 指针类型，支持 nullptr
  uint64_t PaddingBudget;
  AlignmentStrategy Strategy;
  uint64_t AlignedBlocksCount;
  std::vector<uint64_t> AlignHistogram;  // 统计填充字节分布
  std::vector<std::pair<uint64_t, uint64_t>> PathAlignHistogram;

public:
  explicit AlignerPass(CallGraph *Graph = nullptr,
                       uint64_t Budget = 0,
                       AlignmentStrategy Strat = Legacy)
      : BinaryFunctionPass(false), CG(Graph), PaddingBudget(Budget), Strategy(Strat),
        AlignedBlocksCount(0) {}

  const char *getName() const override { return "aligner"; }

  void alignBlocks(BinaryFunction &Function, const MCCodeEmitter *Emitter);
  uint64_t computePathHeat(const std::vector<BinaryBasicBlock *> &Path,
                           BinaryFunction &Function);
  void alignPath(BinaryFunction &Function,
                 const std::vector<BinaryBasicBlock *> &Path,
                 const MCCodeEmitter *Emitter,
                 uint64_t CacheLineSize, uint64_t FetchWidth);

  Error runOnFunctions(BinaryContext &BC) override;
};

} // namespace bolt
} // namespace llvm

#endif // BOLT_PASSES_ALIGNER_H
