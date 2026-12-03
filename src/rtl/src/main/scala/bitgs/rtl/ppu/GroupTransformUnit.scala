package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.{
  Fp32AddPipeline,
  Fp32CorrectionToFloat,
  Fp32QuantizeWithExponent,
  Fp32ScaleDownPowerOfTwo,
  Fp32SharedExponent,
}
import chisel3._
import chisel3.util.{Cat, Decoupled, Enum, isPow2, log2Ceil}

final class GaussianGroupAttribute(parameters: BitGSParameters) extends Bundle {
  val groupId = UInt(24.W)
  val attributeStream = UInt(8.W)
  val values = Vec(parameters.ppu.groupSize, UInt(32.W))
}

final class LayeredGaussianGroupAttribute(parameters: BitGSParameters) extends Bundle {
  private val layerCount = parameters.ppu.refinementLayers + 1

  val groupId = UInt(24.W)
  val attributeStream = UInt(8.W)
  val base = UInt(32.W)
  val exponents = Vec(layerCount, SInt(10.W))
  val corrections = Vec(layerCount, Vec(parameters.ppu.groupSize, SInt(8.W)))
  val residualBounds = Vec(layerCount, UInt(32.W))
}

/** Power-of-two-lane scalar-component GTU.
  *
  * Attribute vectors are streamed one component at a time. A four-level FP32
  * reduction tree forms the group mean, after which the same residual
  * subtractors recursively emit one 8-bit and four 4-bit correction layers.
  */
final class GroupTransformUnit(parameters: BitGSParameters) extends Module {
  require(parameters.ppu.groupSize >= 2 && isPow2(parameters.ppu.groupSize))
  require(parameters.ppu.refinementLayers == 4)
  private val lanes = parameters.ppu.groupSize
  private val layerCount = parameters.ppu.refinementLayers + 1
  private val layerIndexBits = log2Ceil(layerCount)

  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new GaussianGroupAttribute(parameters)))
    val output = Decoupled(new LayeredGaussianGroupAttribute(parameters))
    val busy = Output(Bool())
  })

  private val idle :: waitMean :: waitInitialResidual :: captureExponent :: captureQuantization :: captureCorrectionFloat :: issueLayerResidual :: waitLayerResidual :: Nil = Enum(8)
  private val state = RegInit(idle)
  private val outputValid = RegInit(false.B)
  private val groupId = Reg(UInt(24.W))
  private val attributeStream = Reg(UInt(8.W))
  private val sourceValues = Reg(Vec(lanes, UInt(32.W)))
  private val mean = Reg(UInt(32.W))
  private val residuals = Reg(Vec(lanes, UInt(32.W)))
  private val layerIndex = Reg(UInt(layerIndexBits.W))
  private val exponents = Reg(Vec(layerCount, SInt(10.W)))
  private val corrections = Reg(Vec(layerCount, Vec(lanes, SInt(8.W))))
  private val residualBounds = Reg(Vec(layerCount, UInt(32.W)))
  private val currentExponent = Reg(SInt(10.W))
  private val quantizedCorrection = Reg(Vec(lanes, SInt(8.W)))
  private val quantizedCorrectionFloat = Reg(Vec(lanes, UInt(32.W)))

  io.input.ready := state === idle && !outputValid
  io.output.valid := outputValid
  io.output.bits.groupId := groupId
  io.output.bits.attributeStream := attributeStream
  io.output.bits.base := mean
  io.output.bits.exponents := exponents
  io.output.bits.corrections := corrections
  io.output.bits.residualBounds := residualBounds
  io.busy := state =/= idle || outputValid

  when(io.input.fire) {
    groupId := io.input.bits.groupId
    attributeStream := io.input.bits.attributeStream
    sourceValues := io.input.bits.values
    state := waitMean
  }

  private val reductionLevels = {
    var previous: Seq[UInt] = io.input.bits.values.toSeq
    var previousValid: Bool = io.input.fire
    (0 until log2Ceil(lanes)).map { _ =>
      val level = Seq.fill(previous.size / 2)(Module(new Fp32AddPipeline))
      for (index <- level.indices) {
        level(index).io.inputValid := previousValid
        level(index).io.left := previous(2 * index)
        level(index).io.right := previous(2 * index + 1)
        level(index).io.subtract := false.B
      }
      previous = level.map(_.io.result)
      previousValid = level.head.io.outputValid
      level
    }
  }
  private val reductionResult = reductionLevels.last.head.io.result
  private val reductionValid = reductionLevels.last.head.io.outputValid

  private val meanScaler = Module(new Fp32ScaleDownPowerOfTwo(log2Ceil(lanes)))
  meanScaler.io.input := reductionResult

  private def balancedMaximum(values: Seq[UInt]): UInt = {
    require(values.nonEmpty)
    if (values.length == 1) {
      values.head
    } else {
      balancedMaximum(values.grouped(2).map {
        case Seq(left, right) => Mux(left >= right, left, right)
        case Seq(left)        => left
      }.toSeq)
    }
  }

  private def maximumMagnitude(values: Seq[UInt]): UInt = balancedMaximum(
    values.map(value => Cat(0.U(1.W), value(30, 0))),
  )

  private def balancedSignedMaximum(values: Seq[SInt]): SInt = {
    require(values.nonEmpty)
    if (values.length == 1) {
      values.head
    } else {
      balancedSignedMaximum(values.grouped(2).map {
        case Seq(left, right) => Mux(left >= right, left, right)
        case Seq(left)        => left
      }.toSeq)
    }
  }

  // Candidate generation and candidate reduction occupy the two existing
  // residual/capture state boundaries. This keeps the recursive layer count
  // unchanged while removing a long exponent-plus-reduction path.
  private val exponent8Candidates = Reg(Vec(lanes, SInt(10.W)))
  private val exponent4Candidates = Reg(Vec(lanes, SInt(10.W)))
  private val exponent8 = balancedSignedMaximum(exponent8Candidates)
  private val exponent4 = balancedSignedMaximum(exponent4Candidates)
  private val selectedExponent = Mux(
    layerIndex === 0.U,
    exponent8,
    exponent4,
  )
  private val selectedMaximum = Mux(layerIndex === 0.U, 127.U, 7.U)
  private val quantizers = Seq.fill(lanes)(Module(new Fp32QuantizeWithExponent(
    emitCorrectionFloat = false,
  )))
  for (lane <- 0 until lanes) {
    quantizers(lane).io.value := residuals(lane)
    quantizers(lane).io.scaleExponent := currentExponent
    quantizers(lane).io.maximumInteger := selectedMaximum
  }

  private val residualSubtractors = Seq.fill(lanes)(Module(new Fp32AddPipeline))
  private val issueInitialResidual = reductionValid
  private val issueQuantizedResidual = state === issueLayerResidual
  for (lane <- 0 until lanes) {
    residualSubtractors(lane).io.inputValid :=
      issueInitialResidual || issueQuantizedResidual
    residualSubtractors(lane).io.left := Mux(
      issueInitialResidual,
      sourceValues(lane),
      residuals(lane),
    )
    residualSubtractors(lane).io.right := Mux(
      issueInitialResidual,
      meanScaler.io.output,
      quantizedCorrectionFloat(lane),
    )
    residualSubtractors(lane).io.subtract := true.B
  }

  private val nextExponent8Candidates = residualSubtractors.map { subtractor =>
    val exponent = Module(new Fp32SharedExponent(127))
    exponent.io.radius := Cat(0.U(1.W), subtractor.io.result(30, 0))
    exponent.io.scaleExponent
  }
  private val nextExponent4Candidates = residualSubtractors.map { subtractor =>
    val exponent = Module(new Fp32SharedExponent(7))
    exponent.io.radius := Cat(0.U(1.W), subtractor.io.result(30, 0))
    exponent.io.scaleExponent
  }

  when(reductionValid) {
    mean := meanScaler.io.output
    state := waitInitialResidual
  }

  when(state === waitInitialResidual && residualSubtractors.head.io.outputValid) {
    for (lane <- 0 until lanes) {
      residuals(lane) := residualSubtractors(lane).io.result
      exponent8Candidates(lane) := nextExponent8Candidates(lane)
      exponent4Candidates(lane) := nextExponent4Candidates(lane)
    }
    layerIndex := 0.U
    state := captureExponent
  }

  when(state === captureExponent) {
    currentExponent := selectedExponent
    exponents(layerIndex) := selectedExponent
    state := captureQuantization
  }

  when(state === captureQuantization) {
    for (lane <- 0 until lanes) {
      corrections(layerIndex)(lane) := quantizers(lane).io.correction
      quantizedCorrection(lane) := quantizers(lane).io.correction
    }
    state := captureCorrectionFloat
  }

  private val correctionEncoders = Seq.fill(lanes)(Module(new Fp32CorrectionToFloat))
  for (lane <- 0 until lanes) {
    correctionEncoders(lane).io.correction := quantizedCorrection(lane)
    correctionEncoders(lane).io.scaleExponent := currentExponent
  }

  when(state === captureCorrectionFloat) {
    for (lane <- 0 until lanes) {
      quantizedCorrectionFloat(lane) := correctionEncoders(lane).io.result
    }
    state := issueLayerResidual
  }

  when(state === issueLayerResidual) {
    state := waitLayerResidual
  }

  private val nextResidualRadius = maximumMagnitude(
    residualSubtractors.map(_.io.result),
  )
  when(state === waitLayerResidual && residualSubtractors.head.io.outputValid) {
    for (lane <- 0 until lanes) {
      residuals(lane) := residualSubtractors(lane).io.result
      exponent8Candidates(lane) := nextExponent8Candidates(lane)
      exponent4Candidates(lane) := nextExponent4Candidates(lane)
    }
    residualBounds(layerIndex) := nextResidualRadius
    when(layerIndex === (layerCount - 1).U) {
      state := idle
      outputValid := true.B
    }.otherwise {
      layerIndex := layerIndex + 1.U
      state := captureExponent
    }
  }

  when(io.output.fire) {
    outputValid := false.B
  }
}
