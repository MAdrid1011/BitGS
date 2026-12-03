package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.{Fp32AddPipeline, Fp32Order}
import chisel3._
import chisel3.util.{RegEnable, log2Ceil}

final class IntervalDecision(parameters: BitGSParameters) extends Bundle {
  private val nodeBits = log2Ceil(parameters.qisu.heapEntries)

  val emitRoot = Bool()
  val refinementIndex = UInt(nodeBits.W)
  val refinementRecord = new QuantizedIntervalRecord(parameters)
}

/** Decides whether the root is ordered or which overlapping interval to refine. */
final class IntervalDecisionUnit(parameters: BitGSParameters) extends Module {
  private val nodeBits = log2Ceil(parameters.qisu.heapEntries)
  private val finalLayer = parameters.ppu.refinementLayers.U

  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val root = Input(new QuantizedIntervalRecord(parameters))
    val left = Input(new QuantizedIntervalRecord(parameters))
    val right = Input(new QuantizedIntervalRecord(parameters))
    val leftValid = Input(Bool())
    val rightValid = Input(Bool())
    val outputValid = Output(Bool())
    val decision = Output(new IntervalDecision(parameters))
  })

  private val chooseLeft = io.leftValid && (
    !io.rightValid || Fp32Order.lessThan(io.left.lower, io.right.lower) ||
      (io.left.lower === io.right.lower && io.left.gaussianId <= io.right.gaussianId)
  )
  private val child = Mux(chooseLeft, io.left, io.right)
  private val childIndex = Mux(chooseLeft, 1.U(nodeBits.W), 2.U(nodeBits.W))
  private val hasChild = io.leftValid || io.rightValid
  private val strictlyOrdered = !hasChild || Fp32Order.lessThan(io.root.upper, child.lower)
  private val exactTieOrdered = hasChild &&
    io.root.currentLayer === finalLayer && child.currentLayer === finalLayer &&
    io.root.lower === io.root.upper && child.lower === child.upper &&
    (Fp32Order.lessThan(io.root.lower, child.lower) ||
      (io.root.lower === child.lower && io.root.gaussianId <= child.gaussianId))
  private val emitRoot = strictlyOrdered || exactTieOrdered

  private val stagedValid = RegNext(io.inputValid, false.B)
  private val emitRootReg = RegEnable(emitRoot, io.inputValid)
  private val childIndexReg = RegEnable(childIndex, io.inputValid)
  private val rootReg = RegEnable(io.root, io.inputValid)
  private val childReg = RegEnable(child, io.inputValid)

  private val rootWidth = Module(new Fp32AddPipeline)
  private val childWidth = Module(new Fp32AddPipeline)
  for ((subtractor, upper, lower) <- Seq(
    (rootWidth, rootReg.upper, rootReg.lower),
    (childWidth, childReg.upper, childReg.lower),
  )) {
    subtractor.io.inputValid := stagedValid
    subtractor.io.left := upper
    subtractor.io.right := lower
    subtractor.io.subtract := true.B
  }

  private val rootCanRefine = rootReg.currentLayer < finalLayer
  private val childCanRefine = childReg.currentLayer < finalLayer
  private val selectRoot = rootCanRefine && (
    !childCanRefine || !Fp32Order.lessThan(rootWidth.io.result, childWidth.io.result)
  )

  io.outputValid := rootWidth.io.outputValid && childWidth.io.outputValid
  io.decision.emitRoot := emitRootReg || (!rootCanRefine && !childCanRefine)
  io.decision.refinementIndex := Mux(selectRoot, 0.U, childIndexReg)
  io.decision.refinementRecord := Mux(selectRoot, rootReg, childReg)
}
