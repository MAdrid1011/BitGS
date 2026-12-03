package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.Fp32Order
import chisel3._
import chisel3.util.{Decoupled, Enum, log2Ceil}

/** Bottom-up heap construction and monotonic interval-update controller. */
final class MonotonicHeapController(parameters: BitGSParameters) extends Module {
  private val entries = parameters.qisu.heapEntries
  private val addressBits = log2Ceil(entries)
  private val countBits = log2Ceil(entries + 1)
  private val finalLayer = parameters.ppu.refinementLayers.U

  val io = IO(new Bundle {
    val tileStart = Flipped(Decoupled(UInt(24.W)))
    val intervalInput = Flipped(Decoupled(new QuantizedIntervalRecord(parameters)))
    val tileCommit = Flipped(Decoupled(Bool()))
    val orderedOutput = Decoupled(new OrderedGaussianRecord(parameters))
    val orderedTileId = Output(UInt(24.W))
    val refinementRequest = Decoupled(new DepthRefinementRequest(parameters))
    val refinementResponse = Flipped(Decoupled(new DepthRefinementResponse(parameters)))
    val heapCount = Output(UInt(countBits.W))
    val orderedOccupancy = Output(UInt(log2Ceil(parameters.qisu.orderedFifoEntries + 1).W))
    val busy = Output(Bool())
  })

  private val Seq(
    idle,
    load,
    buildRead,
    buildWait,
    sinkCheck,
    sinkWait,
    sinkDecide,
    sinkFinish,
    decisionIssue,
    decisionWait,
    deleteWait,
    refineRequest,
    refineWait,
    drain,
  ) = Enum(14)
  private val returnBuild :: returnDelete :: returnRefine :: Nil = Enum(3)
  private val state = RegInit(idle)
  private val sinkReturn = RegInit(returnBuild)
  private val tileId = Reg(UInt(24.W))
  private val heapCount = RegInit(0.U(countBits.W))
  private val buildParent = Reg(UInt(addressBits.W))
  private val holeIndex = Reg(UInt(addressBits.W))
  private val activeNode = Reg(new QuantizedIntervalRecord(parameters))
  private val selectedChild = Reg(new QuantizedIntervalRecord(parameters))
  private val selectedChildIndex = Reg(UInt(addressBits.W))
  private val pendingRefinementIndex = Reg(UInt(addressBits.W))
  private val pendingRefinement = Reg(new QuantizedIntervalRecord(parameters))

  private val heap = Module(new TileHeapBuffer(parameters))
  private val roots = Module(new RootRegisterFile(parameters))
  private val decision = Module(new IntervalDecisionUnit(parameters))
  private val ordered = Module(new OrderedGaussianFifo(parameters))

  heap.io.readAEnable := false.B
  heap.io.readAAddress := 0.U
  heap.io.readBEnable := false.B
  heap.io.readBAddress := 0.U
  heap.io.writeEnable := false.B
  heap.io.writeAddress := 0.U
  heap.io.writeData := 0.U.asTypeOf(new QuantizedIntervalRecord(parameters))
  roots.io.writeEnable := false.B
  roots.io.writeIndex := 0.U
  roots.io.writeData := 0.U.asTypeOf(new QuantizedIntervalRecord(parameters))

  io.tileStart.ready := state === idle
  io.intervalInput.ready := state === load && heapCount < entries.U && !io.tileCommit.valid
  io.tileCommit.ready := state === load && !io.intervalInput.valid
  io.orderedOutput <> ordered.io.output
  io.orderedTileId := tileId
  io.heapCount := heapCount
  io.orderedOccupancy := ordered.io.occupancy
  io.busy := state =/= idle || !ordered.io.empty

  ordered.io.input.valid := false.B
  ordered.io.input.bits := 0.U.asTypeOf(new OrderedGaussianRecord(parameters))
  io.refinementRequest.valid := state === refineRequest
  io.refinementRequest.bits.tileId := tileId
  io.refinementRequest.bits.nodeIndex := pendingRefinementIndex
  io.refinementRequest.bits.gaussianId := pendingRefinement.gaussianId
  io.refinementRequest.bits.nextLayer := pendingRefinement.currentLayer + 1.U
  io.refinementRequest.bits.previousLower := pendingRefinement.lower
  io.refinementRequest.bits.previousUpper := pendingRefinement.upper
  io.refinementResponse.ready := state === refineWait

  decision.io.inputValid := state === decisionIssue && ordered.io.input.ready
  decision.io.root := roots.io.records(0)
  decision.io.left := roots.io.records(1)
  decision.io.right := roots.io.records(2)
  decision.io.leftValid := heapCount > 1.U
  decision.io.rightValid := heapCount > 2.U

  private def writeHeap(index: UInt, record: QuantizedIntervalRecord): Unit = {
    heap.io.writeEnable := true.B
    heap.io.writeAddress := index
    heap.io.writeData := record
    roots.io.writeEnable := index < parameters.qisu.rootRegisterEntries.U
    roots.io.writeIndex := index(1, 0)
    roots.io.writeData := record
  }

  private def nodeLess(left: QuantizedIntervalRecord, right: QuantizedIntervalRecord): Bool =
    Fp32Order.lessThan(left.lower, right.lower) ||
      (left.lower === right.lower && left.gaussianId < right.gaussianId)

  when(io.tileStart.fire) {
    tileId := io.tileStart.bits
    heapCount := 0.U
    state := load
  }

  when(io.intervalInput.fire) {
    val record = Wire(new QuantizedIntervalRecord(parameters))
    record := io.intervalInput.bits
    if (!parameters.mode.dynamicLoading) {
      record.upper := io.intervalInput.bits.lower
      record.currentLayer := finalLayer
    }
    record.valid := true.B
    writeHeap(heapCount(addressBits - 1, 0), record)
    heapCount := heapCount + 1.U
  }

  when(io.tileCommit.fire) {
    when(heapCount === 0.U) {
      state := drain
    }.elsewhen(heapCount === 1.U) {
      state := decisionIssue
    }.otherwise {
      buildParent := (heapCount >> 1).asUInt - 1.U
      state := buildRead
    }
  }

  when(state === buildRead) {
    heap.io.readAEnable := true.B
    heap.io.readAAddress := buildParent
    state := buildWait
  }

  when(state === buildWait) {
    activeNode := heap.io.readAData
    holeIndex := buildParent
    sinkReturn := returnBuild
    state := sinkCheck
  }

  private val leftChildWide = (holeIndex << 1) + 1.U
  private val rightChildWide = leftChildWide + 1.U
  private val hasLeftChild = leftChildWide < heapCount
  when(state === sinkCheck) {
    when(hasLeftChild) {
      heap.io.readAEnable := true.B
      heap.io.readAAddress := leftChildWide(addressBits - 1, 0)
      heap.io.readBEnable := rightChildWide < heapCount
      heap.io.readBAddress := rightChildWide(addressBits - 1, 0)
      state := sinkWait
    }.otherwise {
      writeHeap(holeIndex, activeNode)
      state := sinkFinish
    }
  }

  when(state === sinkWait) {
    val rightValid = rightChildWide < heapCount
    val chooseRight = rightValid && nodeLess(heap.io.readBData, heap.io.readAData)
    selectedChild := Mux(chooseRight, heap.io.readBData, heap.io.readAData)
    selectedChildIndex := Mux(
      chooseRight,
      rightChildWide(addressBits - 1, 0),
      leftChildWide(addressBits - 1, 0),
    )
    state := sinkDecide
  }

  when(state === sinkDecide) {
    when(nodeLess(selectedChild, activeNode)) {
      writeHeap(holeIndex, selectedChild)
      holeIndex := selectedChildIndex
      state := sinkCheck
    }.otherwise {
      writeHeap(holeIndex, activeNode)
      state := sinkFinish
    }
  }

  when(state === sinkFinish) {
    when(sinkReturn === returnBuild) {
      when(buildParent === 0.U) {
        state := decisionIssue
      }.otherwise {
        buildParent := buildParent - 1.U
        state := buildRead
      }
    }.otherwise {
      state := decisionIssue
    }
  }

  when(state === decisionIssue && ordered.io.input.ready) {
    state := decisionWait
  }

  private val emitDecision = state === decisionWait &&
    decision.io.outputValid && decision.io.decision.emitRoot
  ordered.io.input.valid := emitDecision
  ordered.io.input.bits.depth := roots.io.records(0).lower
  ordered.io.input.bits.gaussianId := roots.io.records(0).gaussianId
  ordered.io.input.bits.currentLayer := roots.io.records(0).currentLayer
  ordered.io.input.bits.reserved := 0.U

  when(state === decisionWait && decision.io.outputValid) {
    when(decision.io.decision.emitRoot) {
      assert(ordered.io.input.ready)
      when(heapCount === 1.U) {
        heapCount := 0.U
        state := drain
      }.otherwise {
        heap.io.readAEnable := true.B
        heap.io.readAAddress := (heapCount - 1.U)(addressBits - 1, 0)
        heapCount := heapCount - 1.U
        state := deleteWait
      }
    }.otherwise {
      pendingRefinementIndex := decision.io.decision.refinementIndex
      pendingRefinement := decision.io.decision.refinementRecord
      state := refineRequest
    }
  }

  when(state === deleteWait) {
    activeNode := heap.io.readAData
    holeIndex := 0.U
    sinkReturn := returnDelete
    state := sinkCheck
  }

  when(io.refinementRequest.fire) {
    state := refineWait
  }

  when(io.refinementResponse.fire) {
    assert(io.refinementResponse.bits.nodeIndex === pendingRefinementIndex)
    assert(io.refinementResponse.bits.gaussianId === pendingRefinement.gaussianId)
    assert(io.refinementResponse.bits.currentLayer > pendingRefinement.currentLayer)
    assert(!Fp32Order.lessThan(io.refinementResponse.bits.lower, pendingRefinement.lower))
    assert(!Fp32Order.greaterThan(io.refinementResponse.bits.upper, pendingRefinement.upper))
    val updated = Wire(new QuantizedIntervalRecord(parameters))
    updated := pendingRefinement
    updated.lower := Fp32Order.maximum(
      pendingRefinement.lower,
      io.refinementResponse.bits.lower,
    )
    updated.upper := Fp32Order.minimum(
      pendingRefinement.upper,
      io.refinementResponse.bits.upper,
    )
    updated.currentLayer := io.refinementResponse.bits.currentLayer
    assert(!Fp32Order.greaterThan(updated.lower, updated.upper))
    activeNode := updated
    holeIndex := pendingRefinementIndex
    sinkReturn := returnRefine
    state := sinkCheck
  }

  when(state === drain && ordered.io.empty) {
    state := idle
  }
}
