package bitgs.rtl.dblu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.memory.{SyncSram, SyncSramParameters}
import chisel3._
import chisel3.util.{Cat, Decoupled, PopCount, PriorityEncoder, Queue, log2Ceil}

final class RoundingFeatureQuery(parameters: BitGSParameters) extends Bundle {
  val attributeStream = UInt(8.W)
  val currentLayer = UInt(3.W)
  val uncertaintyIndex = SInt(6.W)
}

final class RoundingFeaturePrediction(parameters: BitGSParameters) extends Bundle {
  val hit = Bool()
  val additionalLayers = UInt(3.W)
  val featureDistance = UInt(5.W)
}

final class RoundingFeatureUpdate(parameters: BitGSParameters) extends Bundle {
  val attributeStream = UInt(8.W)
  val currentLayer = UInt(3.W)
  val uncertaintyIndex = SInt(6.W)
  val actualAdditionalLayers = UInt(3.W)
}

private final class CamCandidate(indexBits: Int) extends Bundle {
  val valid = Bool()
  val distance = UInt(5.W)
  val delta = UInt(3.W)
  val index = UInt(indexBits.W)
}

private final class PendingRefinement(mergeIndexBits: Int, blockIndexBits: Int)
    extends Bundle {
  val mergeIndex = UInt(mergeIndexBits.W)
  val address = UInt(64.W)
  val burstAddress = UInt(64.W)
  val blockIndex = UInt(blockIndexBits.W)
}

final class DynamicBitLevelLoadingUnitIO(parameters: BitGSParameters) extends Bundle {
  val query = Flipped(Decoupled(new RoundingFeatureQuery(parameters)))
  val prediction = Decoupled(new RoundingFeaturePrediction(parameters))
  val update = Flipped(Decoupled(new RoundingFeatureUpdate(parameters)))
  val load = Flipped(Decoupled(new RefinementLoadRequest(parameters)))
  val flushAssembly = Input(Bool())
  val dramRequest = Decoupled(new DramReadRequest(parameters))
  val dramResponse = Flipped(Decoupled(new DramReadResponse(parameters)))
  val refinement = Decoupled(new RefinementLayerResponse(parameters))
  val idle = Output(Bool())
}

/** Dynamic precision reuse, request merging, and refinement-burst assembly. */
final class DynamicBitLevelLoadingUnit(parameters: BitGSParameters) extends Module {
  val io = IO(new DynamicBitLevelLoadingUnitIO(parameters))

  private val outputValid = RegInit(false.B)
  private val outputBits = Reg(new RoundingFeaturePrediction(parameters))
  io.prediction.valid := outputValid
  io.prediction.bits := outputBits

  private val outputReady = !outputValid || io.prediction.ready
  private val queryStageValid = RegInit(false.B)
  private val queryStage = Reg(new RoundingFeatureQuery(parameters))

  if (!parameters.mode.dynamicLoading) {
    val bypassStageValid = RegInit(false.B)
    val bypassStage = Reg(new RoundingFeatureQuery(parameters))
    val bypassStageReady = !bypassStageValid || outputReady
    val queryStageReady = !queryStageValid || bypassStageReady
    io.query.ready := queryStageReady
    when(queryStageReady) {
      queryStageValid := io.query.valid
      when(io.query.valid) {
        queryStage := io.query.bits
      }
    }
    when(bypassStageReady) {
      bypassStageValid := queryStageValid
      when(queryStageValid) {
        bypassStage := queryStage
      }
    }
    io.update.ready := true.B
    when(outputReady) {
      outputValid := bypassStageValid
      when(bypassStageValid) {
        outputBits.hit := false.B
        outputBits.additionalLayers := Mux(
          bypassStage.currentLayer >= parameters.ppu.refinementLayers.U,
          0.U,
          parameters.ppu.refinementLayers.U - bypassStage.currentLayer,
        )
        outputBits.featureDistance := 0.U
      }
    }
  } else {
    val entryCount = parameters.dblu.roundingFeatureEntries
    val featureBits = parameters.dblu.roundingFeatureBits
    val featurePositionBits = parameters.dblu.roundingFeaturePositionBits
    val indexBits = log2Ceil(entryCount)
    val storedEntryBits = parameters.dblu.roundingFeatureEntryBits - 2
    val entries = Mem(entryCount, UInt(storedEntryBits.W))
    val validMask = RegInit(0.U(entryCount.W))
    val recentMask = RegInit(0.U(entryCount.W))
    val confidence = RegInit(VecInit(Seq.fill(entryCount)(1.U(2.W))))
    val replacementPointer = RegInit(0.U(indexBits.W))
    val queryTouchValid = RegInit(false.B)
    val queryTouchIndex = Reg(UInt(indexBits.W))

    object Entry {
      val FeatureLow = 0
      val FeatureHigh = FeatureLow + featurePositionBits - 1
      val DeltaLow = FeatureHigh + 1
      val DeltaHigh = DeltaLow + 2
      val LayerLow = DeltaHigh + 1
      val LayerHigh = LayerLow + 2
      val StreamLow = LayerHigh + 1
      val StreamHigh = StreamLow + 7

      require(StreamHigh + 1 == parameters.dblu.roundingFeatureEntryBits - 2)

      def pack(
        stream: UInt,
        layer: UInt,
        delta: UInt,
        feature: UInt,
      ): UInt = Cat(stream, layer, delta, feature)
    }

    def thermometerPrefixLength(index: SInt, layer: UInt): UInt = {
      val nonnegative = Mux(index < 0.S, 0.U, index.asUInt)
      val remainingLayers = Mux(
        layer >= parameters.ppu.refinementLayers.U,
        0.U,
        parameters.ppu.refinementLayers.U - layer,
      )
      val maximumBits = remainingLayers * parameters.cbru.digitBits.U
      val clamped = Mux(nonnegative > maximumBits, maximumBits, nonnegative)
      clamped(featurePositionBits - 1, 0)
    }

    val queryFeature = thermometerPrefixLength(
      queryStage.uncertaintyIndex,
      queryStage.currentLayer,
    )
    val queryCandidates = (0 until entryCount).map { entryIndex =>
      val entry = entries(entryIndex)
      val candidate = Wire(new CamCandidate(indexBits))
      candidate.valid := validMask(entryIndex) &&
        entry(Entry.StreamHigh, Entry.StreamLow) === queryStage.attributeStream &&
        entry(Entry.LayerHigh, Entry.LayerLow) === queryStage.currentLayer
      val storedFeature = entry(Entry.FeatureHigh, Entry.FeatureLow)
      candidate.distance := Mux(
        storedFeature >= queryFeature,
        storedFeature - queryFeature,
        queryFeature - storedFeature,
      )
      candidate.delta := entry(Entry.DeltaHigh, Entry.DeltaLow)
      candidate.index := entryIndex.U
      candidate
    }

    def selectCloser(left: CamCandidate, right: CamCandidate): CamCandidate = {
      val selected = Wire(new CamCandidate(indexBits))
      val chooseRight = right.valid && (
        !left.valid ||
          right.distance < left.distance ||
          (right.distance === left.distance && right.delta > left.delta)
      )
      selected := Mux(chooseRight, right, left)
      selected
    }

    val firstReduction = queryCandidates.grouped(2).map {
      case Seq(left, right) => selectCloser(left, right)
      case Seq(single)      => single
    }.toSeq
    val candidateStageValid = RegInit(false.B)
    val candidateStage = Reg(Vec(firstReduction.length, new CamCandidate(indexBits)))
    val candidateStageReady = !candidateStageValid || outputReady
    val queryStageReady = !queryStageValid || candidateStageReady
    io.query.ready := queryStageReady
    when(queryStageReady) {
      queryStageValid := io.query.valid
      when(io.query.valid) {
        queryStage := io.query.bits
      }
    }
    when(candidateStageReady) {
      candidateStageValid := queryStageValid
      when(queryStageValid) {
        candidateStage := VecInit(firstReduction)
      }
    }

    var reductionLevel: Seq[CamCandidate] = candidateStage.toSeq
    while (reductionLevel.length > 1) {
      reductionLevel = reductionLevel.grouped(2).map {
        case Seq(left, right) => selectCloser(left, right)
        case Seq(single)      => single
      }.toSeq
    }
    val selectedCandidate = reductionLevel.head

    when(outputReady) {
      outputValid := candidateStageValid
      when(candidateStageValid) {
        outputBits.hit := selectedCandidate.valid
        outputBits.additionalLayers := Mux(
          selectedCandidate.valid,
          selectedCandidate.delta,
          1.U,
        )
        outputBits.featureDistance := Mux(
          selectedCandidate.valid,
          selectedCandidate.distance,
          0.U,
        )
      }
    }
    queryTouchValid := outputReady && candidateStageValid && selectedCandidate.valid
    when(outputReady && candidateStageValid && selectedCandidate.valid) {
      queryTouchIndex := selectedCandidate.index
    }

    val updateFeature = thermometerPrefixLength(
      io.update.bits.uncertaintyIndex,
      io.update.bits.currentLayer,
    )
    val exactMatch = Wire(Vec(entryCount, Bool()))
    val invalidEntry = Wire(Vec(entryCount, Bool()))
    for (entryIndex <- 0 until entryCount) {
      val entry = entries(entryIndex)
      exactMatch(entryIndex) := validMask(entryIndex) &&
        entry(Entry.StreamHigh, Entry.StreamLow) === io.update.bits.attributeStream &&
        entry(Entry.LayerHigh, Entry.LayerLow) === io.update.bits.currentLayer &&
        entry(Entry.FeatureHigh, Entry.FeatureLow) === updateFeature
      invalidEntry(entryIndex) := !validMask(entryIndex)
    }
    val hasExactMatch = exactMatch.asUInt.orR
    val hasInvalidEntry = invalidEntry.asUInt.orR
    val exactIndex = PriorityEncoder(exactMatch.asUInt)
    val invalidIndex = PriorityEncoder(invalidEntry.asUInt)
    val updateIndex = Mux(
      hasExactMatch,
      exactIndex,
      Mux(hasInvalidEntry, invalidIndex, replacementPointer),
    )
    io.update.ready := hasExactMatch || hasInvalidEntry || !recentMask(replacementPointer)

    val sweepReplacement = io.update.valid && !io.update.ready
    val afterSweep = Mux(
      sweepReplacement,
      recentMask.bitSet(replacementPointer, false.B),
      recentMask,
    )
    val afterQuery = Mux(
      queryTouchValid,
      afterSweep.bitSet(queryTouchIndex, true.B),
      afterSweep,
    )
    val afterUpdate = Mux(
      io.update.fire,
      afterQuery.bitSet(updateIndex, true.B),
      afterQuery,
    )
    recentMask := afterUpdate

    val existingEntry = entries(exactIndex)
    val existingDelta = existingEntry(Entry.DeltaHigh, Entry.DeltaLow)
    val existingConf = confidence(exactIndex)
    val sameDelta = io.update.bits.actualAdditionalLayers === existingDelta
    val nextDelta = Mux(
      hasExactMatch,
      Mux(sameDelta || existingConf > 0.U, existingDelta, io.update.bits.actualAdditionalLayers),
      io.update.bits.actualAdditionalLayers,
    )
    val nextConf = Mux(
      hasExactMatch,
      Mux(
        sameDelta,
        Mux(existingConf === 3.U, 3.U, existingConf + 1.U),
        Mux(existingConf > 0.U, existingConf - 1.U, 1.U),
      ),
      1.U(2.W),
    )

    when(io.update.fire) {
      entries.write(updateIndex, Entry.pack(
        stream = io.update.bits.attributeStream,
        layer = io.update.bits.currentLayer,
        delta = nextDelta,
        feature = updateFeature,
      ))
      confidence(updateIndex) := nextConf
      validMask := validMask.bitSet(updateIndex, true.B)
      when(!hasExactMatch && !hasInvalidEntry) {
        replacementPointer := replacementPointer + 1.U
      }
    }
    when(sweepReplacement) {
      replacementPointer := replacementPointer + 1.U
    }
  }

  private val mergeEntries = parameters.dblu.requestMergeEntries
  private val assemblyEntries = parameters.dblu.burstAssemblyEntries
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)
  private val mergeIndexBits = log2Ceil(mergeEntries)
  private val assemblyIndexBits = log2Ceil(assemblyEntries)
  private val groupIndexBits = log2Ceil(parameters.ppu.groupSize)
  private val burstOffsetBits = log2Ceil(parameters.dram.burstBytes)
  private val refinementBlockBytes =
    parameters.ppu.groupSize * parameters.cbru.digitBits / 8
  private val blockOffsetBits = log2Ceil(refinementBlockBytes)
  private val blocksPerBurst = parameters.dram.burstBytes / refinementBlockBytes
  private val blockIndexBits = log2Ceil(blocksPerBurst)
  private val blockBits = refinementBlockBytes * 8

  private val mergeValid = RegInit(VecInit(Seq.fill(mergeEntries)(false.B)))
  private val mergeInFlight = RegInit(VecInit(Seq.fill(mergeEntries)(false.B)))
  private val mergeGaussianId = Reg(Vec(mergeEntries, UInt(24.W)))
  private val mergeGaussianInGroup = Reg(Vec(mergeEntries, UInt(groupIndexBits.W)))
  private val mergeStream = Reg(Vec(mergeEntries, UInt(8.W)))
  private val mergeNextLayer = Reg(Vec(mergeEntries, UInt(layerBits.W)))
  private val mergeTargetLayer = Reg(Vec(mergeEntries, UInt(layerBits.W)))
  private val mergeIssuedLayer = Reg(Vec(mergeEntries, UInt(layerBits.W)))
  private val mergeNextAddress = Reg(Vec(mergeEntries, UInt(64.W)))
  private val mergeIssuedAddress = Reg(Vec(mergeEntries, UInt(64.W)))
  private val mergeLayerStride = Reg(Vec(mergeEntries, UInt(64.W)))
  private val mergeWaitingContexts = Reg(Vec(mergeEntries, UInt(parameters.cbru.contexts.W)))

  private val assemblyValid = RegInit(VecInit(Seq.fill(assemblyEntries)(false.B)))
  private val assemblyReady = RegInit(VecInit(Seq.fill(assemblyEntries)(false.B)))
  private val assemblyIssued = RegInit(VecInit(Seq.fill(assemblyEntries)(false.B)))
  private val assemblyReturned = RegInit(VecInit(Seq.fill(assemblyEntries)(false.B)))
  private val assemblyAddress = Reg(Vec(assemblyEntries, UInt(64.W)))
  private val assemblyBlockMask = Reg(Vec(assemblyEntries, UInt(blocksPerBurst.W)))
  private val assemblyMergeMask = Reg(Vec(assemblyEntries, UInt(mergeEntries.W)))

  private val returnActive = RegInit(false.B)
  private val returnAssemblyIndex = Reg(UInt(assemblyIndexBits.W))
  private val layerBuffer = Module(new SyncSram(SyncSramParameters(
    depth = assemblyEntries,
    dataBits = parameters.dram.burstBytes * 8,
  )))

  private val matchingLoad = Wire(Vec(mergeEntries, Bool()))
  private val matchingGaussian = Wire(Vec(mergeEntries, Bool()))
  private val emptyMergeEntry = Wire(Vec(mergeEntries, Bool()))
  for (entry <- 0 until mergeEntries) {
    matchingLoad(entry) := mergeValid(entry) &&
      mergeGaussianId(entry) === io.load.bits.gaussianId &&
      mergeStream(entry) === io.load.bits.attributeStream
    matchingGaussian(entry) := mergeValid(entry) &&
      mergeGaussianId(entry) === io.load.bits.gaussianId
    emptyMergeEntry(entry) := !mergeValid(entry)
  }
  private val hasMatchingLoad = matchingLoad.asUInt.orR
  private val hasMatchingGaussian = matchingGaussian.asUInt.orR
  private val hasEmptyMergeEntry = emptyMergeEntry.asUInt.orR
  private val matchingLoadIndex = PriorityEncoder(matchingLoad.asUInt)
  private val emptyMergeIndex = PriorityEncoder(emptyMergeEntry.asUInt)
  private val selectedLoadIndex = Mux(hasMatchingLoad, matchingLoadIndex, emptyMergeIndex)
  private val requestedTarget = if (parameters.mode.dynamicLoading) {
    val sum = io.load.bits.currentLayer +& io.load.bits.additionalLayers
    Mux(sum > parameters.ppu.refinementLayers.U, parameters.ppu.refinementLayers.U, sum)
  } else {
    parameters.ppu.refinementLayers.U
  }

  io.load.ready := !io.refinement.valid && (
    hasMatchingLoad || (!hasMatchingGaussian && hasEmptyMergeEntry)
  )

  when(io.load.fire) {
    assert(io.load.bits.additionalLayers =/= 0.U)
    assert(io.load.bits.firstLayerAddress(blockOffsetBits - 1, 0) === 0.U)
    when(hasMatchingLoad) {
      when(requestedTarget > mergeTargetLayer(selectedLoadIndex)) {
        mergeTargetLayer(selectedLoadIndex) := requestedTarget
      }
      mergeWaitingContexts(selectedLoadIndex) :=
        mergeWaitingContexts(selectedLoadIndex) | io.load.bits.waitingContexts
    }.otherwise {
      mergeValid(selectedLoadIndex) := true.B
      mergeInFlight(selectedLoadIndex) := false.B
      mergeGaussianId(selectedLoadIndex) := io.load.bits.gaussianId
      mergeGaussianInGroup(selectedLoadIndex) := io.load.bits.gaussianInGroup
      mergeStream(selectedLoadIndex) := io.load.bits.attributeStream
      mergeNextLayer(selectedLoadIndex) := io.load.bits.currentLayer + 1.U
      mergeTargetLayer(selectedLoadIndex) := requestedTarget
      mergeNextAddress(selectedLoadIndex) := io.load.bits.firstLayerAddress
      mergeLayerStride(selectedLoadIndex) := io.load.bits.layerStrideBytes
      mergeWaitingContexts(selectedLoadIndex) := io.load.bits.waitingContexts
    }
  }

  private val issuableMergeEntry = Wire(Vec(mergeEntries, Bool()))
  for (entry <- 0 until mergeEntries) {
    issuableMergeEntry(entry) := mergeValid(entry) && !mergeInFlight(entry) &&
      mergeNextLayer(entry) <= mergeTargetLayer(entry)
  }
  private val hasIssuableMergeEntry = issuableMergeEntry.asUInt.orR
  private val selectedMergeIndex = PriorityEncoder(issuableMergeEntry.asUInt)

  private val pendingRefinement = Module(new Queue(
    new PendingRefinement(mergeIndexBits, blockIndexBits),
    entries = 2,
    pipe = true,
  ))
  private val issueValid = RegInit(false.B)
  private val issueMergeIndex = Reg(UInt(mergeIndexBits.W))
  private val issueAddress = Reg(UInt(64.W))
  private val issueReady = !issueValid || pendingRefinement.io.enq.ready
  when(issueReady) {
    issueValid := hasIssuableMergeEntry
  }
  when(issueReady && hasIssuableMergeEntry) {
    val selectedAddress = mergeNextAddress(selectedMergeIndex)
    issueMergeIndex := selectedMergeIndex
    issueAddress := selectedAddress
    mergeInFlight(selectedMergeIndex) := true.B
    mergeIssuedLayer(selectedMergeIndex) := mergeNextLayer(selectedMergeIndex)
    mergeIssuedAddress(selectedMergeIndex) := selectedAddress
  }
  pendingRefinement.io.enq.valid := issueValid
  pendingRefinement.io.enq.bits.mergeIndex := issueMergeIndex
  pendingRefinement.io.enq.bits.address := issueAddress
  pendingRefinement.io.enq.bits.burstAddress := Cat(
    issueAddress(63, burstOffsetBits),
    0.U(burstOffsetBits.W),
  )
  pendingRefinement.io.enq.bits.blockIndex :=
    issueAddress(burstOffsetBits - 1, blockOffsetBits)

  private val pendingMergeIndex = pendingRefinement.io.deq.bits.mergeIndex
  private val pendingBurstAddress = pendingRefinement.io.deq.bits.burstAddress
  private val pendingBlockIndex = pendingRefinement.io.deq.bits.blockIndex

  private val matchingAssemblyEntry = Wire(Vec(assemblyEntries, Bool()))
  private val emptyAssemblyEntry = Wire(Vec(assemblyEntries, Bool()))
  for (entry <- 0 until assemblyEntries) {
    matchingAssemblyEntry(entry) := assemblyValid(entry) && !assemblyIssued(entry) &&
      assemblyAddress(entry) === pendingBurstAddress
    emptyAssemblyEntry(entry) := !assemblyValid(entry)
  }
  private val hasMatchingAssemblyEntry = matchingAssemblyEntry.asUInt.orR
  private val hasEmptyAssemblyEntry = emptyAssemblyEntry.asUInt.orR
  private val matchingAssemblyIndex = PriorityEncoder(matchingAssemblyEntry.asUInt)
  private val emptyAssemblyIndex = PriorityEncoder(emptyAssemblyEntry.asUInt)
  private val selectedAssemblyIndex = Mux(
    hasMatchingAssemblyEntry,
    matchingAssemblyIndex,
    emptyAssemblyIndex,
  )
  private val assemblyAcceptsMerge = hasMatchingAssemblyEntry || hasEmptyAssemblyEntry
  private val submitRefinement = pendingRefinement.io.deq.valid && assemblyAcceptsMerge
  pendingRefinement.io.deq.ready := assemblyAcceptsMerge

  when(submitRefinement) {
    val oldBlockMask = Mux(
      hasMatchingAssemblyEntry,
      assemblyBlockMask(selectedAssemblyIndex),
      0.U(blocksPerBurst.W),
    )
    val oldMergeMask = Mux(
      hasMatchingAssemblyEntry,
      assemblyMergeMask(selectedAssemblyIndex),
      0.U(mergeEntries.W),
    )
    val newBlockMask = oldBlockMask.bitSet(pendingBlockIndex, true.B)
    val newMergeMask = oldMergeMask.bitSet(pendingMergeIndex, true.B)

    assemblyValid(selectedAssemblyIndex) := true.B
    assemblyIssued(selectedAssemblyIndex) := false.B
    assemblyAddress(selectedAssemblyIndex) := pendingBurstAddress
    assemblyBlockMask(selectedAssemblyIndex) := newBlockMask
    assemblyMergeMask(selectedAssemblyIndex) := newMergeMask
    assemblyReady(selectedAssemblyIndex) := newBlockMask.andR
  }

  private val anyMergeInFlight = (0 until mergeEntries)
    .map(entry => mergeValid(entry) && mergeInFlight(entry))
    .reduce(_ || _)
  private val automaticAssemblyFlush =
    (!hasIssuableMergeEntry && !issueValid &&
      !pendingRefinement.io.deq.valid && anyMergeInFlight) ||
      (pendingRefinement.io.deq.valid && !assemblyAcceptsMerge)

  when(io.flushAssembly || automaticAssemblyFlush) {
    for (entry <- 0 until assemblyEntries) {
      when(assemblyValid(entry) && !assemblyIssued(entry)) {
        assemblyReady(entry) := true.B
      }
    }
  }

  private val issuableAssemblyEntry = Wire(Vec(assemblyEntries, Bool()))
  for (entry <- 0 until assemblyEntries) {
    issuableAssemblyEntry(entry) :=
      assemblyValid(entry) && assemblyReady(entry) && !assemblyIssued(entry)
  }
  private val hasIssuableAssemblyEntry = issuableAssemblyEntry.asUInt.orR
  private val dramIssueIndex = PriorityEncoder(issuableAssemblyEntry.asUInt)

  io.dramRequest.valid := hasIssuableAssemblyEntry
  io.dramRequest.bits.address := assemblyAddress(dramIssueIndex)
  io.dramRequest.bits.tag := dramIssueIndex
  when(io.dramRequest.fire) {
    assemblyIssued(dramIssueIndex) := true.B
  }

  private val responseTag = io.dramResponse.bits.tag
  io.dramResponse.ready := assemblyValid(responseTag) &&
    assemblyIssued(responseTag) && !assemblyReturned(responseTag)
  layerBuffer.io.writeEnable := io.dramResponse.fire
  layerBuffer.io.writeAddress := responseTag
  layerBuffer.io.writeData := io.dramResponse.bits.data
  when(io.dramResponse.fire) {
    assemblyReturned(responseTag) := true.B
  }

  private val returnableAssemblyEntry = Wire(Vec(assemblyEntries, Bool()))
  for (entry <- 0 until assemblyEntries) {
    returnableAssemblyEntry(entry) := assemblyValid(entry) &&
      assemblyReturned(entry) && assemblyMergeMask(entry).orR
  }
  private val hasReturnableAssemblyEntry = returnableAssemblyEntry.asUInt.orR
  private val nextReturnAssemblyIndex = PriorityEncoder(returnableAssemblyEntry.asUInt)
  private val startLayerBufferRead = !returnActive && hasReturnableAssemblyEntry
  layerBuffer.io.readEnable := startLayerBufferRead
  layerBuffer.io.readAddress := nextReturnAssemblyIndex
  when(startLayerBufferRead) {
    returnActive := true.B
    returnAssemblyIndex := nextReturnAssemblyIndex
  }

  private val activeReturnMask = assemblyMergeMask(returnAssemblyIndex)
  private val selectedReturnIndex = PriorityEncoder(activeReturnMask)
  private val returnBlockIndex = mergeIssuedAddress(selectedReturnIndex)(
    burstOffsetBits - 1,
    blockOffsetBits,
  )
  private val returnBlocks = VecInit((0 until blocksPerBurst).map { block =>
    layerBuffer.io.readData((block + 1) * blockBits - 1, block * blockBits)
  })
  private val returnCorrections = VecInit((0 until parameters.ppu.groupSize).map { gaussian =>
    returnBlocks(returnBlockIndex)(
      (gaussian + 1) * parameters.cbru.digitBits - 1,
      gaussian * parameters.cbru.digitBits,
    )
  })
  private val returningLastLayer =
    mergeIssuedLayer(selectedReturnIndex) >= mergeTargetLayer(selectedReturnIndex)

  io.refinement.valid := returnActive && activeReturnMask.orR
  io.refinement.bits.gaussianId := mergeGaussianId(selectedReturnIndex)
  io.refinement.bits.attributeStream := mergeStream(selectedReturnIndex)
  io.refinement.bits.layer := mergeIssuedLayer(selectedReturnIndex)
  io.refinement.bits.correction :=
    returnCorrections(mergeGaussianInGroup(selectedReturnIndex))
  io.refinement.bits.waitingContexts := mergeWaitingContexts(selectedReturnIndex)
  io.refinement.bits.last := returningLastLayer

  when(io.refinement.fire) {
    val remainingReturns = activeReturnMask.bitSet(selectedReturnIndex, false.B)
    assemblyMergeMask(returnAssemblyIndex) := remainingReturns
    when(!remainingReturns.orR) {
      returnActive := false.B
      assemblyValid(returnAssemblyIndex) := false.B
      assemblyReady(returnAssemblyIndex) := false.B
      assemblyIssued(returnAssemblyIndex) := false.B
      assemblyReturned(returnAssemblyIndex) := false.B
    }

    when(returningLastLayer) {
      mergeValid(selectedReturnIndex) := false.B
      mergeInFlight(selectedReturnIndex) := false.B
    }.otherwise {
      mergeInFlight(selectedReturnIndex) := false.B
      mergeNextLayer(selectedReturnIndex) := mergeIssuedLayer(selectedReturnIndex) + 1.U
      mergeNextAddress(selectedReturnIndex) :=
        mergeIssuedAddress(selectedReturnIndex) + mergeLayerStride(selectedReturnIndex)
    }
  }

  io.idle := !mergeValid.asUInt.orR && !assemblyValid.asUInt.orR &&
    !issueValid && !pendingRefinement.io.deq.valid && !returnActive && !outputValid
}
