package bitgs.rtl

sealed abstract class AblationMode(
  val id: String,
  val dynamicLoading: Boolean,
  val bitRendering: Boolean,
)

object AblationMode {
  case object Base extends AblationMode("asic_base", dynamicLoading = false, bitRendering = false)
  case object DynamicLoading
      extends AblationMode("asic_dynamic_loading", dynamicLoading = true, bitRendering = false)
  case object BitRendering
      extends AblationMode("asic_bit_rendering", dynamicLoading = false, bitRendering = true)
  case object BitGS extends AblationMode("asic_bitgs", dynamicLoading = true, bitRendering = true)

  val all: Seq[AblationMode] = Seq(Base, DynamicLoading, BitRendering, BitGS)
}

final case class DramParameters(
  burstBytes: Int = 64,
  coldReadLatencyCycles: Int = 120,
  maximumOutstandingReads: Int = 64,
  peakReadBytesPerSecond: Long = 204800000000L,
) {
  require(burstBytes > 0 && isPowerOfTwo(burstBytes))
  require(coldReadLatencyCycles > 0)
  require(maximumOutstandingReads > 0)
  require(peakReadBytesPerSecond > 0)

  private def isPowerOfTwo(value: Int): Boolean = (value & (value - 1)) == 0
}

final case class PpuParameters(
  lanes: Int = 16,
  groupSize: Int = 16,
  coarseBatchCycles: Int = 28,
  positionRefinementBatchCycles: Int = 8,
  shapeRefinementBatchCycles: Int = 11,
  combinedRefinementBatchCycles: Int = 14,
  refinementLayers: Int = 4,
  initialCorrectionBits: Int = 8,
  refinementCorrectionBits: Int = 4,
  readyQueueEntries: Int = 32,
  projectionStateBanks: Int = 16,
  projectionStateRowsPerBank: Int = 32,
  coordinateBits: Int = 32,
  coordinateFractionBits: Int = 8,
  tileEdgePixels: Int = 16,
) {
  require(lanes > 0 && groupSize == lanes)
  require(refinementLayers > 0)
  require(initialCorrectionBits == 8)
  require(refinementCorrectionBits == 4)
  require(readyQueueEntries >= 2 * lanes)
  require(projectionStateBanks == lanes)
  require(projectionStateRowsPerBank > 1 && isPowerOfTwo(projectionStateRowsPerBank))
  require(coordinateBits > coordinateFractionBits)
  require(tileEdgePixels > 0 && isPowerOfTwo(tileEdgePixels))

  private def isPowerOfTwo(value: Int): Boolean = (value & (value - 1)) == 0
}

final case class QisuParameters(
  heapEntries: Int = 256,
  heapRecordBits: Int = 96,
  heapBanks: Int = 2,
  rootRegisterEntries: Int = 3,
  orderedFifoEntries: Int = 32,
  orderedFifoRecordBits: Int = 64,
  keysPerCycle: Int = 16,
  baselineRadixPasses: Int = 6,
  heapCompareWidth: Int = 3,
) {
  require(heapEntries > 1 && isPowerOfTwo(heapEntries))
  require(heapBanks == 2)
  require(rootRegisterEntries == 3)
  require(heapCompareWidth == rootRegisterEntries)
  require(baselineRadixPasses > 0)
  require(orderedFifoEntries > 0 && isPowerOfTwo(orderedFifoEntries))

  private def isPowerOfTwo(value: Int): Boolean = (value & (value - 1)) == 0
}

final case class DbluParameters(
  roundingFeatureEntries: Int = 32,
  roundingFeatureEntryBits: Int = 21,
  roundingFeatureBits: Int = 16,
  roundingFeaturePositionBits: Int = 5,
  requestMergeEntries: Int = 32,
  burstAssemblyEntries: Int = 32,
  camLookupCycles: Int = 3,
  requestMergeCycles: Int = 1,
) {
  require(roundingFeatureEntries > 0 && isPowerOfTwo(roundingFeatureEntries))
  require(requestMergeEntries == roundingFeatureEntries)
  require(burstAssemblyEntries == requestMergeEntries)
  require(roundingFeatureBits == 16)
  require((1 << roundingFeaturePositionBits) > roundingFeatureBits)

  private def isPowerOfTwo(value: Int): Boolean = (value & (value - 1)) == 0
}

final case class CbruParameters(
  pixelStateBuffers: Int = 2,
  pixelsPerBuffer: Int = 256,
  pixelStateBits: Int = 128,
  pixelStateBanksPerBuffer: Int = 16,
  gcuLanes: Int = 6,
  pixelsPerGcuLane: Int = 4,
  contexts: Int = 32,
  dppaContexts: Int = 12,
  colorChannels: Int = 3,
  significandBits: Int = 24,
  digitBits: Int = 4,
  digitsPerOperand: Int = 6,
  partialProductMultipliers: Int = 18,
  dedicatedDppaInstances: Int = 46,
  reconfigurableDppaInstances: Int = 18,
  carrySaveWindowBits: Int = 48,
  remainingDiagonalEntries: Int = 11,
  roundingCheckContextsPerInstancePerCycle: Int = 2,
  diagonalRoundingCheckCycles: Int = 1,
  partialProductReuseSlots: Int = 7,
  partialProductReuseTableBytes: Int = 2048,
  partialProductReuseEntryBits: Int = 8,
  nonzeroVisibilityDigitValues: Int = 15,
) {
  require(pixelStateBuffers == 2)
  require(pixelsPerBuffer > 0 && isPowerOfTwo(pixelsPerBuffer))
  require(
    pixelStateBanksPerBuffer > 0 &&
      isPowerOfTwo(pixelStateBanksPerBuffer) &&
      pixelsPerBuffer % pixelStateBanksPerBuffer == 0,
  )
  require(gcuLanes > 0 && pixelsPerGcuLane > 0)
  require(contexts > 0 && isPowerOfTwo(contexts))
  require(dppaContexts >= partialProductMultipliers / colorChannels)
  require(significandBits == digitBits * digitsPerOperand)
  require(partialProductMultipliers == colorChannels * digitsPerOperand)
  require(dedicatedDppaInstances + reconfigurableDppaInstances > 0)
  require(dedicatedDppaInstances > 0)
  require(2 * reconfigurableDppaInstances <= dedicatedDppaInstances)
  require(remainingDiagonalEntries == 2 * digitsPerOperand - 1)
  require(roundingCheckContextsPerInstancePerCycle > 0)
  require(diagonalRoundingCheckCycles == 1)
  require(partialProductReuseSlots > 0)
  require(partialProductReuseTableBytes > 0 && isPowerOfTwo(partialProductReuseTableBytes))
  require(partialProductReuseEntryBits == 2 * digitBits)
  require(nonzeroVisibilityDigitValues == (1 << digitBits) - 1)

  val maximumDppaInstances: Int = dedicatedDppaInstances + reconfigurableDppaInstances
  val physicalDppaInstances: Int = dedicatedDppaInstances
  val reconfigurableDppaFirstPhysicalInstance: Int = reconfigurableDppaInstances
  val referenceBlendingLanes: Int = maximumDppaInstances
  val contributionLanes: Int = gcuLanes * pixelsPerGcuLane
  val pixelStateBanks: Int = pixelStateBuffers * pixelStateBanksPerBuffer
  val partialProductReuseEntriesPerSlot: Int =
    colorChannels * digitsPerOperand * nonzeroVisibilityDigitValues
  val partialProductReuseLogicalEntries: Int =
    partialProductReuseSlots * partialProductReuseEntriesPerSlot
  val partialProductReusePhysicalEntries: Int =
    partialProductReuseTableBytes * 8 / partialProductReuseEntryBits
  require(partialProductReuseLogicalEntries <= partialProductReusePhysicalEntries)
  private val referenceRoundingCheckerLanes =
    referenceBlendingLanes * roundingCheckContextsPerInstancePerCycle
  private val residentRoundingCheckerLanes =
    physicalDppaInstances * roundingCheckContextsPerInstancePerCycle
  private val distributedRoundingCheckerLanes =
    referenceRoundingCheckerLanes - residentRoundingCheckerLanes
  require(distributedRoundingCheckerLanes >= 0)
  require(distributedRoundingCheckerLanes <= physicalDppaInstances)

  /** Number of 4-bit product slots implemented by one physical DPPA bank.
    * The first reconfigurableDppaInstances banks accept one additional row
    * from the segmented GCU multiplier fabric when bit rendering is enabled.
    */
  def physicalPartialProductMultipliers(index: Int, bitRendering: Boolean): Int = {
    require(index >= 0 && index < physicalDppaInstances)
    val borrowedRows = physicalLogicalCapacity(index, bitRendering) - 1
    partialProductMultipliers * (1 + borrowedRows)
  }

  /** Checker lanes are spread across the resident banks instead of following
    * the borrowed multiplier rows. This preserves the reference aggregate
    * checker rate without duplicating context state in a paired bank.
    */
  def physicalRoundingCheckerLanes(index: Int, bitRendering: Boolean): Int = {
    require(index >= 0 && index < physicalDppaInstances)
    roundingCheckContextsPerInstancePerCycle +
      (if (bitRendering && index < distributedRoundingCheckerLanes) 1 else 0)
  }

  def physicalLogicalCapacity(index: Int, bitRendering: Boolean): Int = {
    require(index >= 0 && index < physicalDppaInstances)
    val first = reconfigurableDppaFirstPhysicalInstance
    val last = first + reconfigurableDppaInstances
    1 + (if (bitRendering && index >= first && index < last) 1 else 0)
  }

  def physicalDppaContexts(index: Int, bitRendering: Boolean): Int = {
    require(index >= 0 && index < physicalDppaInstances)
    if (bitRendering) {
      (partialProductMultipliers / colorChannels) *
        physicalLogicalCapacity(index, bitRendering)
    } else {
      dppaContexts
    }
  }

  def logicalToPhysicalDppa(index: Int): Int = {
    require(index >= 0 && index < maximumDppaInstances)
    if (index < physicalDppaInstances) {
      index
    } else {
      reconfigurableDppaFirstPhysicalInstance + index - physicalDppaInstances
    }
  }

  private def isPowerOfTwo(value: Int): Boolean = (value & (value - 1)) == 0
}

final case class BitGSParameters(
  mode: AblationMode = AblationMode.BitGS,
  clockHz: Long = 1000000000L,
  dram: DramParameters = DramParameters(),
  ppu: PpuParameters = PpuParameters(),
  qisu: QisuParameters = QisuParameters(),
  dblu: DbluParameters = DbluParameters(),
  cbru: CbruParameters = CbruParameters(),
) {
  require(clockHz > 0)
  require(ppu.groupSize == ppu.lanes)
  require(qisu.orderedFifoEntries == dblu.requestMergeEntries)
  require(cbru.contexts == dblu.requestMergeEntries)
  require((ppu.groupSize * cbru.digitBits) % 8 == 0)
  require(dram.burstBytes % (ppu.groupSize * cbru.digitBits / 8) == 0)
}

object BitGSParameters {
  /** Small-capacity implementation of the production datapath used only by
    * cycle-accurate Verilator regressions. Arithmetic widths, refinement
    * layers, digitization, and all four ablation switches remain unchanged.
    */
  def verification(mode: AblationMode): BitGSParameters = BitGSParameters(
    mode = mode,
    ppu = PpuParameters(
      lanes = 2,
      groupSize = 2,
      readyQueueEntries = 4,
      projectionStateBanks = 2,
      projectionStateRowsPerBank = 4,
    ),
    qisu = QisuParameters(
      heapEntries = 8,
      orderedFifoEntries = 8,
      keysPerCycle = 2,
    ),
    dblu = DbluParameters(
      roundingFeatureEntries = 8,
      requestMergeEntries = 8,
      burstAssemblyEntries = 8,
    ),
    cbru = CbruParameters(
      pixelsPerBuffer = 16,
      pixelStateBanksPerBuffer = 2,
      gcuLanes = 1,
      pixelsPerGcuLane = 1,
      contexts = 8,
      dppaContexts = 8,
      dedicatedDppaInstances = 1,
      reconfigurableDppaInstances = 0,
    ),
  )
}
