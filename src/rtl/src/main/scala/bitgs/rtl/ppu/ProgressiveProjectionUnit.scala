package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.{Arbiter, Decoupled, MuxLookup, Queue, log2Ceil}

/** PPU scheduling shell shared by GTU/CoPU/PRU execution.
  *
  * The three compact queues store individual refinement tasks even though the
  * producer and engines transfer up to sixteen tasks per cycle. CoPU executes
  * refinement work only when queue reserve or remaining service time warrants
  * it; PRU continuously selects the largest weighted refinement backlog.
  */
final class ProgressiveProjectionUnit(parameters: BitGSParameters) extends Module {
  private val queueCountBits = log2Ceil(parameters.ppu.readyQueueEntries + 1)
  private val selectionBits = 3
  private val selectNone = 0.U(selectionBits.W)
  private val selectPosition = 1.U(selectionBits.W)
  private val selectShape = 2.U(selectionBits.W)
  private val selectCombined = 3.U(selectionBits.W)
  private val selectCoarse = 4.U(selectionBits.W)

  val io = IO(new Bundle {
    val groupTransformInput = Flipped(Decoupled(new GaussianGroupAttribute(parameters)))
    val groupTransformOutput = Decoupled(new LayeredGaussianGroupAttribute(parameters))
    val coarseInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val positionInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val shapeInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val combinedInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val stateWrite = Flipped(Decoupled(new ProjectionStateWriteBatch(parameters)))
    val completion = Decoupled(new ProjectedBatch(parameters))
    val tileColumns = Input(UInt(16.W))
    val tileRows = Input(UInt(16.W))
    val positionOccupancy = Output(UInt(queueCountBits.W))
    val shapeOccupancy = Output(UInt(queueCountBits.W))
    val combinedOccupancy = Output(UInt(queueCountBits.W))
    val coarseWorkCycles = Output(UInt(24.W))
    val refinementWorkCycles = Output(UInt(24.W))
    val idle = Output(Bool())
  })

  private val coarseQueue = Module(new Queue(
    new ProjectionBatch(parameters),
    parameters.ppu.readyQueueEntries,
  ))
  private val positionQueue = Module(new ProjectionTaskQueue(
    parameters,
  ))
  private val shapeQueue = Module(new ProjectionTaskQueue(
    parameters,
  ))
  private val combinedQueue = Module(new ProjectionTaskQueue(
    parameters,
  ))
  private val stateBuffer = Module(new ProjectionStateBuffer(parameters))
  private val copu = Module(new ProjectionEngine(parameters))
  private val pru = Module(new ProjectionEngine(parameters))
  private val completionArbiter = Module(new Arbiter(new ProjectedBatch(parameters), 2))
  private val dispatchStageValid = RegInit(false.B)
  private val dispatchStageBits = Reg(new ProjectionBatch(parameters))
  private val dispatchStageTargetPru = Reg(Bool())

  private val groupTransformBusy = WireDefault(false.B)
  if (parameters.mode.dynamicLoading) {
    val gtu = Module(new GroupTransformUnit(parameters))
    gtu.io.input <> io.groupTransformInput
    io.groupTransformOutput <> gtu.io.output
    groupTransformBusy := gtu.io.busy
  } else {
    io.groupTransformInput.ready := io.groupTransformOutput.ready
    io.groupTransformOutput.valid := io.groupTransformInput.valid
    io.groupTransformOutput.bits.groupId := io.groupTransformInput.bits.groupId
    io.groupTransformOutput.bits.attributeStream := io.groupTransformInput.bits.attributeStream
    io.groupTransformOutput.bits.base := io.groupTransformInput.bits.values(0)
    for (layer <- 0 until parameters.ppu.refinementLayers + 1) {
      io.groupTransformOutput.bits.exponents(layer) := 0.S
      io.groupTransformOutput.bits.residualBounds(layer) := 0.U
      for (lane <- 0 until parameters.ppu.groupSize) {
        io.groupTransformOutput.bits.corrections(layer)(lane) := 0.S
      }
    }
  }
  coarseQueue.io.enq <> io.coarseInput
  if (parameters.mode.dynamicLoading) {
    positionQueue.io.input <> io.positionInput
    shapeQueue.io.input <> io.shapeInput
    combinedQueue.io.input <> io.combinedInput
  } else {
    for ((queueInput, externalInput) <- Seq(
      (positionQueue.io.input, io.positionInput),
      (shapeQueue.io.input, io.shapeInput),
      (combinedQueue.io.input, io.combinedInput),
    )) {
      queueInput.valid := false.B
      queueInput.bits := externalInput.bits
      externalInput.ready := true.B
    }
  }
  when(io.coarseInput.fire) {
    assert(io.coarseInput.bits.kind === ProjectionWorkKind.coarse)
  }
  when(io.positionInput.fire && parameters.mode.dynamicLoading.B) {
    assert(io.positionInput.bits.kind === ProjectionWorkKind.position)
  }
  when(io.shapeInput.fire && parameters.mode.dynamicLoading.B) {
    assert(io.shapeInput.bits.kind === ProjectionWorkKind.shape)
  }
  when(io.combinedInput.fire && parameters.mode.dynamicLoading.B) {
    assert(io.combinedInput.bits.kind === ProjectionWorkKind.combined)
  }

  copu.io.tileColumns := io.tileColumns
  copu.io.tileRows := io.tileRows
  pru.io.tileColumns := io.tileColumns
  pru.io.tileRows := io.tileRows
  completionArbiter.io.in(0) <> pru.io.output
  completionArbiter.io.in(1) <> copu.io.output

  io.completion.valid := completionArbiter.io.out.valid
  io.completion.bits := completionArbiter.io.out.bits
  completionArbiter.io.out.ready := io.completion.ready && stateBuffer.io.writeInput.ready

  private val completionWrite = Wire(new ProjectionStateWriteBatch(parameters))
  for (lane <- 0 until parameters.ppu.lanes) {
    completionWrite.lanes(lane).valid :=
      lane.U < completionArbiter.io.out.bits.count
    completionWrite.lanes(lane).address :=
      completionArbiter.io.out.bits.tasks(lane).task.stateAddress
    completionWrite.lanes(lane).state := completionArbiter.io.out.bits.tasks(lane).state
  }
  stateBuffer.io.writeInput.valid := Mux(
    completionArbiter.io.out.valid,
    io.completion.ready,
    io.stateWrite.valid,
  )
  stateBuffer.io.writeInput.bits := Mux(
    completionArbiter.io.out.valid,
    completionWrite,
    io.stateWrite.bits,
  )
  io.stateWrite.ready := !completionArbiter.io.out.valid && stateBuffer.io.writeInput.ready

  io.positionOccupancy := positionQueue.io.occupancy
  io.shapeOccupancy := shapeQueue.io.occupancy
  io.combinedOccupancy := combinedQueue.io.occupancy

  private def batchCycles(layerWork: UInt, serviceCycles: Int): UInt = {
    val batches = (layerWork + (parameters.ppu.lanes - 1).U) >> log2Ceil(parameters.ppu.lanes)
    batches * serviceCycles.U
  }

  private val positionWork = batchCycles(
    positionQueue.io.layerWork,
    parameters.ppu.positionRefinementBatchCycles,
  )
  private val shapeWork = batchCycles(
    shapeQueue.io.layerWork,
    parameters.ppu.shapeRefinementBatchCycles,
  )
  private val combinedWork = batchCycles(
    combinedQueue.io.layerWork,
    parameters.ppu.combinedRefinementBatchCycles,
  )
  private val queuedRefinementWork = positionWork +& shapeWork +& combinedWork
  private val refinementWork = queuedRefinementWork +& pru.io.cyclesRemaining
  private val coarseWork =
    coarseQueue.io.count * parameters.ppu.coarseBatchCycles.U +& Mux(
      copu.io.busy && copu.io.activeKind === ProjectionWorkKind.coarse,
      copu.io.cyclesRemaining,
      0.U,
    )
  io.coarseWorkCycles := coarseWork
  io.refinementWorkCycles := refinementWork

  private val pruSelection = WireDefault(selectNone)
  when(combinedQueue.io.output.valid &&
    combinedWork >= shapeWork && combinedWork >= positionWork) {
    pruSelection := selectCombined
  }.elsewhen(shapeQueue.io.output.valid && shapeWork >= positionWork) {
    pruSelection := selectShape
  }.elsewhen(positionQueue.io.output.valid) {
    pruSelection := selectPosition
  }
  private val dispatchTargetPru = RegInit(false.B)
  private val pruAcceptingBufferedWork =
    stateBuffer.io.readOutput.valid && dispatchTargetPru && pru.io.input.ready
  private val copuAcceptingBufferedWork =
    stateBuffer.io.readOutput.valid && !dispatchTargetPru && copu.io.input.ready
  private val pruCanReserve = pru.io.input.ready && !pruAcceptingBufferedWork
  private val copuCanReserve = copu.io.input.ready && !copuAcceptingBufferedWork
  private val dispatchStageReady = !dispatchStageValid || stateBuffer.io.readInput.ready
  private val pruWillIssue = dispatchStageReady &&
    pruCanReserve && pruSelection =/= selectNone

  private val positionAvailable = positionQueue.io.output.valid && !(
    pruWillIssue && pruSelection === selectPosition
  )
  private val shapeAvailable = shapeQueue.io.output.valid && !(
    pruWillIssue && pruSelection === selectShape
  )
  private val combinedAvailable = combinedQueue.io.output.valid && !(
    pruWillIssue && pruSelection === selectCombined
  )
  private val positionFree = parameters.ppu.readyQueueEntries.U - positionQueue.io.occupancy
  private val shapeFree = parameters.ppu.readyQueueEntries.U - shapeQueue.io.occupancy
  private val combinedFree = parameters.ppu.readyQueueEntries.U - combinedQueue.io.occupancy
  private val positionPressure = positionAvailable && positionFree < parameters.ppu.lanes.U
  private val shapePressure = shapeAvailable && shapeFree < parameters.ppu.lanes.U
  private val combinedPressure = combinedAvailable && combinedFree < parameters.ppu.lanes.U
  private val hasPressure = positionPressure || shapePressure || combinedPressure

  private val pressureSelection = WireDefault(selectNone)
  when(positionPressure &&
    (!shapePressure || positionFree <= shapeFree) &&
    (!combinedPressure || positionFree <= combinedFree)) {
    pressureSelection := selectPosition
  }.elsewhen(shapePressure && (!combinedPressure || shapeFree <= combinedFree)) {
    pressureSelection := selectShape
  }.elsewhen(combinedPressure) {
    pressureSelection := selectCombined
  }

  private val largestAvailableSelection = WireDefault(selectNone)
  when(combinedAvailable &&
    combinedWork >= shapeWork && combinedWork >= positionWork) {
    largestAvailableSelection := selectCombined
  }.elsewhen(shapeAvailable && shapeWork >= positionWork) {
    largestAvailableSelection := selectShape
  }.elsewhen(positionAvailable) {
    largestAvailableSelection := selectPosition
  }.elsewhen(shapeAvailable) {
    largestAvailableSelection := selectShape
  }.elsewhen(combinedAvailable) {
    largestAvailableSelection := selectCombined
  }

  private val copuSelection = WireDefault(selectNone)
  when(hasPressure) {
    copuSelection := pressureSelection
  }.elsewhen(refinementWork > coarseWork && largestAvailableSelection =/= selectNone) {
    copuSelection := largestAvailableSelection
  }.elsewhen(coarseQueue.io.deq.valid) {
    copuSelection := selectCoarse
  }.elsewhen(largestAvailableSelection =/= selectNone) {
    copuSelection := largestAvailableSelection
  }

  private def selectedBatch(selection: UInt): ProjectionBatch = MuxLookup(
    selection,
    positionQueue.io.output.bits,
  )(Seq(
    selectShape -> shapeQueue.io.output.bits,
    selectCombined -> combinedQueue.io.output.bits,
    selectCoarse -> coarseQueue.io.deq.bits,
  ))

  pru.io.input.valid := stateBuffer.io.readOutput.valid && dispatchTargetPru
  pru.io.input.bits := stateBuffer.io.readOutput.bits
  copu.io.input.valid := stateBuffer.io.readOutput.valid && !dispatchTargetPru
  copu.io.input.bits := stateBuffer.io.readOutput.bits
  stateBuffer.io.readOutput.ready := Mux(
    dispatchTargetPru,
    pru.io.input.ready,
    copu.io.input.ready,
  )

  private val dispatchToPru = pruWillIssue
  private val dispatchSelection = Mux(dispatchToPru, pruSelection, copuSelection)
  private val dispatchValid = Mux(
    dispatchToPru,
    pruSelection =/= selectNone,
    copuCanReserve && copuSelection =/= selectNone,
  )
  when(dispatchStageReady) {
    dispatchStageValid := dispatchValid
    when(dispatchValid) {
      dispatchStageBits := selectedBatch(dispatchSelection)
      dispatchStageTargetPru := dispatchToPru
    }
  }

  stateBuffer.io.readInput.valid := dispatchStageValid
  stateBuffer.io.readInput.bits := dispatchStageBits
  when(stateBuffer.io.readInput.fire) {
    dispatchTargetPru := dispatchStageTargetPru
  }

  positionQueue.io.output.ready := dispatchStageReady && dispatchValid &&
    dispatchSelection === selectPosition
  shapeQueue.io.output.ready := dispatchStageReady && dispatchValid &&
    dispatchSelection === selectShape
  combinedQueue.io.output.ready := dispatchStageReady && dispatchValid &&
    dispatchSelection === selectCombined
  coarseQueue.io.deq.ready := dispatchStageReady && dispatchValid &&
    dispatchSelection === selectCoarse

  io.idle := !groupTransformBusy && !copu.io.busy && !pru.io.busy && !dispatchStageValid &&
    !stateBuffer.io.readOutput.valid &&
    !completionArbiter.io.out.valid && !coarseQueue.io.deq.valid &&
    positionQueue.io.occupancy === 0.U && shapeQueue.io.occupancy === 0.U &&
    combinedQueue.io.occupancy === 0.U
}
