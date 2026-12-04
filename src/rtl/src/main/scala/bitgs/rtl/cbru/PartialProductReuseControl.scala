package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import bitgs.rtl.memory.{SyncSram, SyncSramParameters}
import chisel3._
import chisel3.util.{Decoupled, PopCount, UIntToOH, log2Ceil}
import circt.stage.ChiselStage

final class ReusePathRequest(parameters: BitGSParameters) extends Bundle {
  private val cbru = parameters.cbru
  val activeGaussianSlot = UInt(log2Ceil(cbru.partialProductReuseSlots).W)
  val tilePixelCoverage = UInt(log2Ceil(cbru.pixelsPerBuffer + 1).W)
  val visibilityDigitMask = UInt(cbru.nonzeroVisibilityDigitValues.W)
  val earlyStopProductsPerPixel = UInt(
    log2Ceil(cbru.colorChannels * cbru.digitsPerOperand * cbru.digitsPerOperand + 1).W,
  )
}

final class ReusePathDecision(parameters: BitGSParameters) extends Bundle {
  private val cbru = parameters.cbru
  private val maximumWork = cbru.pixelsPerBuffer * cbru.colorChannels *
    cbru.digitsPerOperand * cbru.digitsPerOperand
  val activeGaussianSlot = UInt(log2Ceil(cbru.partialProductReuseSlots).W)
  val useReusePath = Bool()
  val reuseFillWork = UInt(log2Ceil(maximumWork + 1).W)
  val diagonalEarlyStopWork = UInt(log2Ceil(maximumWork + 1).W)
}

final class PartialProductLookup(parameters: BitGSParameters) extends Bundle {
  private val cbru = parameters.cbru
  val activeGaussianSlot = UInt(log2Ceil(cbru.partialProductReuseSlots).W)
  val channel = UInt(log2Ceil(cbru.colorChannels).W)
  val colorDigitIndex = UInt(log2Ceil(cbru.digitsPerOperand).W)
  val visibilityNibble = UInt(cbru.digitBits.W)
  val colorNibble = UInt(cbru.digitBits.W)
  val consumerMask = UInt(cbru.maximumDppaInstances.W)
}

final class PartialProductMultiplierRequest(parameters: BitGSParameters) extends Bundle {
  private val cbru = parameters.cbru
  val visibilityNibble = UInt(cbru.digitBits.W)
  val colorNibble = UInt(cbru.digitBits.W)
}

final class PartialProductReuseResponse(parameters: BitGSParameters) extends Bundle {
  private val cbru = parameters.cbru
  val product = UInt(cbru.partialProductReuseEntryBits.W)
  val hit = Bool()
  val consumerMask = UInt(cbru.maximumDppaInstances.W)
}

/** CPC control for Gaussian-tile partial-product reuse.
  *
  * The table contains no multiplier. A miss is issued to the existing fixed
  * GCU/DPPA multiplier fabric and written back when that fabric returns the
  * eight-bit product. Equal-key consumers are represented by one mask, so a
  * hit or fill response broadcasts one product to every requesting slice.
  */
final class PartialProductReuseControl(parameters: BitGSParameters) extends Module {
  private val cbru = parameters.cbru
  private val slots = cbru.partialProductReuseSlots
  private val entriesPerSlot = cbru.partialProductReuseEntriesPerSlot
  private val tableEntries = cbru.partialProductReusePhysicalEntries
  private val tableAddressBits = log2Ceil(tableEntries)
  private val slotBits = log2Ceil(slots)
  private val workBits = log2Ceil(
    cbru.pixelsPerBuffer * cbru.colorChannels * cbru.digitsPerOperand *
      cbru.digitsPerOperand + 1,
  )
  private val sharedSlices = cbru.reconfigurableDppaInstances

  val io = IO(new Bundle {
    val pathRequest = Flipped(Decoupled(new ReusePathRequest(parameters)))
    val pathDecision = Decoupled(new ReusePathDecision(parameters))
    val lookup = Flipped(Decoupled(new PartialProductLookup(parameters)))
    val response = Decoupled(new PartialProductReuseResponse(parameters))
    val multiplierRequest = Decoupled(new PartialProductMultiplierRequest(parameters))
    val multiplierResponse = Flipped(Decoupled(UInt(cbru.partialProductReuseEntryBits.W)))
    val gcuSliceRequest = Input(UInt(sharedSlices.W))
    val dppaSliceRequest = Input(UInt(sharedSlices.W))
    val gcuSliceGrant = Output(UInt(sharedSlices.W))
    val dppaSliceGrant = Output(UInt(sharedSlices.W))
  })

  private val table = Module(new SyncSram(SyncSramParameters(
    depth = tableEntries,
    dataBits = cbru.partialProductReuseEntryBits,
  )))
  private val validBitmap = RegInit(VecInit(Seq.fill(slots)(0.U(entriesPerSlot.W))))
  private val reusePath = RegInit(VecInit(Seq.fill(slots)(false.B)))

  private val pathDecisionValid = RegInit(false.B)
  private val pathDecision = Reg(new ReusePathDecision(parameters))
  io.pathDecision.valid := pathDecisionValid
  io.pathDecision.bits := pathDecision
  io.pathRequest.ready := !pathDecisionValid || io.pathDecision.ready

  private val activeVisibilityDigits = PopCount(io.pathRequest.bits.visibilityDigitMask)
  private val reuseFillWork = activeVisibilityDigits *
    (cbru.colorChannels * cbru.digitsPerOperand).U
  private val diagonalEarlyStopWork = io.pathRequest.bits.tilePixelCoverage *
    io.pathRequest.bits.earlyStopProductsPerPixel
  when(io.pathRequest.fire) {
    assert(io.pathRequest.bits.activeGaussianSlot < slots.U)
    assert(io.pathRequest.bits.tilePixelCoverage <= cbru.pixelsPerBuffer.U)
    assert(
      io.pathRequest.bits.earlyStopProductsPerPixel <=
        (cbru.colorChannels * cbru.digitsPerOperand * cbru.digitsPerOperand).U,
    )
    val slot = io.pathRequest.bits.activeGaussianSlot
    val chooseReuse = reuseFillWork < diagonalEarlyStopWork
    reusePath(slot) := chooseReuse
    validBitmap(slot) := 0.U
    pathDecision.activeGaussianSlot := slot
    pathDecision.useReusePath := chooseReuse
    pathDecision.reuseFillWork := reuseFillWork
    pathDecision.diagonalEarlyStopWork := diagonalEarlyStopWork(workBits - 1, 0)
    pathDecisionValid := true.B
  }.elsewhen(io.pathDecision.fire) {
    pathDecisionValid := false.B
  }

  private val readPending = RegInit(false.B)
  private val missPending = RegInit(false.B)
  private val responseValid = RegInit(false.B)
  private val pendingAddress = Reg(UInt(tableAddressBits.W))
  private val pendingSlot = Reg(UInt(slotBits.W))
  private val pendingEntry = Reg(UInt(log2Ceil(entriesPerSlot).W))
  private val pendingValid = Reg(Bool())
  private val pendingVisibilityNibble = Reg(UInt(cbru.digitBits.W))
  private val pendingColorNibble = Reg(UInt(cbru.digitBits.W))
  private val pendingConsumerMask = Reg(UInt(cbru.maximumDppaInstances.W))
  private val response = Reg(new PartialProductReuseResponse(parameters))

  private val slotOffset = io.lookup.bits.activeGaussianSlot * entriesPerSlot.U
  private val channelOffset = io.lookup.bits.channel *
    (cbru.digitsPerOperand * cbru.nonzeroVisibilityDigitValues).U
  private val colorOffset = io.lookup.bits.colorDigitIndex *
    cbru.nonzeroVisibilityDigitValues.U
  private val visibilityOffset = io.lookup.bits.visibilityNibble - 1.U
  private val entryWithinSlot = channelOffset + colorOffset + visibilityOffset
  private val lookupAddress = slotOffset + entryWithinSlot

  private val controllerIdle = !readPending && !missPending && !responseValid
  io.lookup.ready := controllerIdle && !io.pathRequest.valid
  table.io.readEnable := io.lookup.fire
  table.io.readAddress := lookupAddress(tableAddressBits - 1, 0)
  when(io.lookup.fire) {
    assert(io.lookup.bits.activeGaussianSlot < slots.U)
    assert(io.lookup.bits.channel < cbru.colorChannels.U)
    assert(io.lookup.bits.colorDigitIndex < cbru.digitsPerOperand.U)
    assert(io.lookup.bits.visibilityNibble =/= 0.U)
    assert(reusePath(io.lookup.bits.activeGaussianSlot))
    pendingAddress := lookupAddress
    pendingSlot := io.lookup.bits.activeGaussianSlot
    pendingEntry := entryWithinSlot
    pendingValid := validBitmap(io.lookup.bits.activeGaussianSlot)(entryWithinSlot)
    pendingVisibilityNibble := io.lookup.bits.visibilityNibble
    pendingColorNibble := io.lookup.bits.colorNibble
    pendingConsumerMask := io.lookup.bits.consumerMask
    readPending := true.B
  }

  io.multiplierRequest.valid := readPending && !pendingValid
  io.multiplierRequest.bits.visibilityNibble := pendingVisibilityNibble
  io.multiplierRequest.bits.colorNibble := pendingColorNibble
  when(io.multiplierRequest.fire) {
    readPending := false.B
    missPending := true.B
  }
  when(readPending && pendingValid) {
    response.product := table.io.readData
    response.hit := true.B
    response.consumerMask := pendingConsumerMask
    responseValid := true.B
    readPending := false.B
  }

  io.multiplierResponse.ready := missPending && !responseValid
  table.io.writeEnable := io.multiplierResponse.fire
  table.io.writeAddress := pendingAddress
  table.io.writeData := io.multiplierResponse.bits
  when(io.multiplierResponse.fire) {
    validBitmap(pendingSlot) := validBitmap(pendingSlot) |
      UIntToOH(pendingEntry, entriesPerSlot)
    response.product := io.multiplierResponse.bits
    response.hit := false.B
    response.consumerMask := pendingConsumerMask
    responseValid := true.B
    missPending := false.B
  }

  io.response.valid := responseValid
  io.response.bits := response
  when(io.response.fire) {
    responseValid := false.B
  }

  when(io.pathRequest.fire && (readPending || missPending)) {
    assert(io.pathRequest.bits.activeGaussianSlot =/= pendingSlot)
  }

  /** Per-slice alternating priority only resolves simultaneous requests. If
    * either side is idle, every requesting slice is granted immediately.
    */
  private val preferDppa = RegInit(0.U(sharedSlices.W))
  private val conflict = io.gcuSliceRequest & io.dppaSliceRequest
  io.dppaSliceGrant := io.dppaSliceRequest &
    (~io.gcuSliceRequest | preferDppa)
  io.gcuSliceGrant := io.gcuSliceRequest &
    (~io.dppaSliceRequest | ~preferDppa)
  preferDppa := preferDppa ^ conflict
  assert((io.gcuSliceGrant & io.dppaSliceGrant) === 0.U)
  assert((io.gcuSliceGrant | io.dppaSliceGrant) ===
    (io.gcuSliceRequest | io.dppaSliceRequest))
}

object EmitPartialProductReuseControl extends App {
  ChiselStage.emitSystemVerilogFile(
    new PartialProductReuseControl(BitGSParameters()),
    Array("--target-dir", "../../.ae-build/rtl/cpc-reuse-control"),
    Array(
      "-disable-all-randomization",
      "-strip-debug-info",
      "-lowering-options=disallowLocalVariables,disallowDeclAssignments,disallowPackedArrays",
    ),
  )
}
