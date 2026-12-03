package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.{Fp32AddPipeline, Fp32FloorToSInt}
import chisel3._
import chisel3.util.{Decoupled, MuxLookup, is, log2Ceil, switch}

/** Shared FP32 projection-correction engine used by CoPU and PRU.
  *
  * Two pipelined FP32 adders per lane first update position/depth and radius,
  * then reuse the same operators to derive the four footprint boundaries. The
  * surrounding microprogram preserves the configured 28/8/11/14-cycle batch
  * service times while the arithmetic remains fully synthesizable.
  */
final class ProjectionEngine(parameters: BitGSParameters) extends Module {
  private val maximumCycles = Seq(
    parameters.ppu.coarseBatchCycles,
    parameters.ppu.positionRefinementBatchCycles,
    parameters.ppu.shapeRefinementBatchCycles,
    parameters.ppu.combinedRefinementBatchCycles,
  ).max
  private val cycleBits = log2Ceil(maximumCycles + 1)
  private val tileShift = log2Ceil(parameters.ppu.tileEdgePixels)
  private val operationBits = 3
  private val opNone = 0.U(operationBits.W)
  private val opPosition = 1.U(operationBits.W)
  private val opDepthRadius = 2.U(operationBits.W)
  private val opBoundaryX = 3.U(operationBits.W)
  private val opBoundaryY = 4.U(operationBits.W)

  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new ProjectionExecutionBatch(parameters)))
    val output = Decoupled(new ProjectedBatch(parameters))
    val tileColumns = Input(UInt(16.W))
    val tileRows = Input(UInt(16.W))
    val busy = Output(Bool())
    val activeKind = Output(UInt(ProjectionWorkKind.bits.W))
    val cyclesRemaining = Output(UInt(cycleBits.W))
  })

  private val active = RegInit(false.B)
  private val remainingCycles = Reg(UInt(cycleBits.W))
  private val elapsedCycles = Reg(UInt(cycleBits.W))
  private val batch = Reg(new ProjectionExecutionBatch(parameters))
  private val updatedStates = Reg(Vec(parameters.ppu.lanes, new ProjectionState(parameters)))
  private val tileMinX = Reg(Vec(parameters.ppu.lanes, SInt(16.W)))
  private val tileMaxX = Reg(Vec(parameters.ppu.lanes, SInt(16.W)))
  private val tileMinY = Reg(Vec(parameters.ppu.lanes, SInt(16.W)))
  private val tileMaxY = Reg(Vec(parameters.ppu.lanes, SInt(16.W)))
  private val resultValid = RegInit(false.B)
  private val result = Reg(new ProjectedBatch(parameters))

  private def serviceCycles(kind: UInt): UInt = MuxLookup(kind, parameters.ppu.coarseBatchCycles.U)(Seq(
    ProjectionWorkKind.position -> parameters.ppu.positionRefinementBatchCycles.U,
    ProjectionWorkKind.shape -> parameters.ppu.shapeRefinementBatchCycles.U,
    ProjectionWorkKind.combined -> parameters.ppu.combinedRefinementBatchCycles.U,
  ))

  io.input.ready := !active && !resultValid
  io.output.valid := resultValid
  io.output.bits := result
  io.busy := active || resultValid
  io.activeKind := batch.work.kind
  io.cyclesRemaining := Mux(active, remainingCycles, 0.U)

  when(io.input.fire) {
    assert(io.input.bits.work.count =/= 0.U)
    active := true.B
    remainingCycles := serviceCycles(io.input.bits.work.kind)
    elapsedCycles := 0.U
    batch := io.input.bits
    updatedStates := io.input.bits.states
  }

  private val operation = WireDefault(opNone)
  private val isCoarse = batch.work.kind === ProjectionWorkKind.coarse
  private val positionCorrection = batch.work.kind === ProjectionWorkKind.position ||
    batch.work.kind === ProjectionWorkKind.combined
  private val shapeCorrection = batch.work.kind === ProjectionWorkKind.shape ||
    batch.work.kind === ProjectionWorkKind.combined
  private val boundaryStart = Mux(
    batch.work.kind === ProjectionWorkKind.position,
    3.U,
    4.U,
  )
  when(active) {
    when(isCoarse) {
      when(elapsedCycles === 0.U) {
        operation := opBoundaryX
      }.elsewhen(elapsedCycles === 1.U) {
        operation := opBoundaryY
      }
    }.otherwise {
      when(elapsedCycles === 0.U) {
        operation := opPosition
      }.elsewhen(elapsedCycles === 1.U) {
        operation := opDepthRadius
      }.elsewhen(elapsedCycles === boundaryStart) {
        operation := opBoundaryX
      }.elsewhen(elapsedCycles === boundaryStart + 1.U) {
        operation := opBoundaryY
      }
    }
  }

  private val addersA = Seq.fill(parameters.ppu.lanes)(Module(new Fp32AddPipeline))
  private val addersB = Seq.fill(parameters.ppu.lanes)(Module(new Fp32AddPipeline))
  private val convertersA = Seq.fill(parameters.ppu.lanes)(Module(new Fp32FloorToSInt))
  private val convertersB = Seq.fill(parameters.ppu.lanes)(Module(new Fp32FloorToSInt))
  for (lane <- 0 until parameters.ppu.lanes) {
    val source = updatedStates(lane)
    val adderA = addersA(lane)
    val adderB = addersB(lane)
    adderA.io.inputValid := operation =/= opNone
    adderB.io.inputValid := operation =/= opNone
    adderA.io.left := MuxLookup(operation, 0.U)(Seq(
      opPosition -> source.screenX,
      opDepthRadius -> source.depth,
      opBoundaryX -> source.screenX,
      opBoundaryY -> source.screenY,
    ))
    adderB.io.left := MuxLookup(operation, 0.U)(Seq(
      opPosition -> source.screenY,
      opDepthRadius -> source.radius,
      opBoundaryX -> source.screenX,
      opBoundaryY -> source.screenY,
    ))
    adderA.io.right := MuxLookup(operation, 0.U)(Seq(
      opPosition -> Mux(positionCorrection, source.deltaX, 0.U),
      opDepthRadius -> Mux(positionCorrection, source.deltaDepth, 0.U),
      opBoundaryX -> source.radius,
      opBoundaryY -> source.radius,
    ))
    adderB.io.right := MuxLookup(operation, 0.U)(Seq(
      opPosition -> Mux(positionCorrection, source.deltaY, 0.U),
      opDepthRadius -> Mux(shapeCorrection, source.deltaRadius, 0.U),
      opBoundaryX -> source.radius,
      opBoundaryY -> source.radius,
    ))
    adderA.io.subtract := operation === opBoundaryX || operation === opBoundaryY
    adderB.io.subtract := false.B
    convertersA(lane).io.value := adderA.io.result
    convertersB(lane).io.value := adderB.io.result
  }

  private val operationDelay1 = RegNext(operation, opNone)
  private val operationDelay2 = RegNext(operationDelay1, opNone)
  private val completedOperation = RegNext(operationDelay2, opNone)
  when(addersA.head.io.outputValid) {
    for (lane <- 0 until parameters.ppu.lanes) {
      val resultA = addersA(lane).io.result
      val resultB = addersB(lane).io.result
      switch(completedOperation) {
        is(opPosition) {
          updatedStates(lane).screenX := resultA
          updatedStates(lane).screenY := resultB
        }
        is(opDepthRadius) {
          updatedStates(lane).depth := resultA
          updatedStates(lane).radius := Mux(resultB(31), 0.U, resultB)
        }
        is(opBoundaryX) {
          tileMinX(lane) := (convertersA(lane).io.result >> tileShift)(15, 0).asSInt
          tileMaxX(lane) := (convertersB(lane).io.result >> tileShift)(15, 0).asSInt
        }
        is(opBoundaryY) {
          tileMinY(lane) := (convertersA(lane).io.result >> tileShift)(15, 0).asSInt
          tileMaxY(lane) := (convertersB(lane).io.result >> tileShift)(15, 0).asSInt
        }
      }
    }
  }

  when(active) {
    elapsedCycles := elapsedCycles + 1.U
    when(remainingCycles === 1.U) {
      active := false.B
      resultValid := true.B
      result.kind := batch.work.kind
      result.count := batch.work.count
      for (lane <- 0 until parameters.ppu.lanes) {
        val sourceTask = batch.work.tasks(lane)
        result.tasks(lane).task := sourceTask
        result.tasks(lane).state := updatedStates(lane)
        result.tasks(lane).state.deltaX := 0.U
        result.tasks(lane).state.deltaY := 0.U
        result.tasks(lane).state.deltaDepth := 0.U
        result.tasks(lane).state.deltaRadius := 0.U
        result.tasks(lane).task.currentLayer := Mux(
          isCoarse,
          sourceTask.currentLayer,
          sourceTask.currentLayer + 1.U,
        )
        result.tasks(lane).task.remainingLayers := Mux(
          isCoarse || sourceTask.remainingLayers === 0.U,
          sourceTask.remainingLayers,
          sourceTask.remainingLayers - 1.U,
        )
        result.tasks(lane).tileMinX := tileMinX(lane)
        result.tasks(lane).tileMaxX := tileMaxX(lane)
        result.tasks(lane).tileMinY := tileMinY(lane)
        result.tasks(lane).tileMaxY := tileMaxY(lane)
        result.tasks(lane).outsideScreen := tileMaxX(lane) < 0.S ||
          tileMaxY(lane) < 0.S || tileMinX(lane) >= io.tileColumns.asSInt ||
          tileMinY(lane) >= io.tileRows.asSInt
      }
    }.otherwise {
      remainingCycles := remainingCycles - 1.U
    }
  }

  when(io.output.fire) {
    resultValid := false.B
  }
}
