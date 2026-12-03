package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.{
  ArithmeticShift,
  Fp32ClampedPositiveIntervalPipeline,
  Fp32PipelineLatency,
}
import chisel3._
import chisel3.util.{
  Cat,
  Decoupled,
  PopCount,
  ShiftRegister,
  UIntToOH,
  log2Ceil,
}

/** Multi-context DPPA. A compacting front end fills the available 4x4
  * multiplier rows from unrelated RGB channels. Lightweight interval-width
  * guards reject checks that cannot close; one exact RGB checker per product
  * row handles only closure candidates. The context pool hides exact-checker
  * feedback latency without speculatively generating lower diagonals.
  */
final class DiagonalPartialProductArray(
  parameters: BitGSParameters,
  residentContexts: Int = -1,
  productMultipliers: Int = -1,
  roundingCheckerLanes: Int = -1,
) extends Module {
  private val channels = parameters.cbru.colorChannels
  private val digits = parameters.cbru.digitsPerOperand
  private val digitBits = parameters.cbru.digitBits
  private val multiplierCount = if (productMultipliers > 0) {
    productMultipliers
  } else {
    parameters.cbru.partialProductMultipliers
  }
  private val contexts = if (residentContexts > 0) {
    residentContexts
  } else {
    parameters.cbru.dppaContexts
  }
  private val contextBits = log2Ceil(contexts)
  private val channelBits = log2Ceil(channels)
  private val checkerLanes = if (roundingCheckerLanes > 0) {
    roundingCheckerLanes
  } else {
    parameters.cbru.roundingCheckContextsPerInstancePerCycle
  }
  private val exactCheckerLanes = 2
  private val maximumDiagonal = parameters.cbru.remainingDiagonalEntries - 1
  require(multiplierCount >= channels)
  require(multiplierCount % channels == 0)
  require(contexts > 1)
  require(checkerLanes > 0)
  require(exactCheckerLanes <= channels)

  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new DiagonalProductTask(parameters)))
    val output = Decoupled(new DiagonalProductResult(parameters))
    val activeContexts = Output(UInt(log2Ceil(contexts + 1).W))
    val busy = Output(Bool())
  })

  private class CheckerIssue extends Bundle {
    val context = UInt(contextBits.W)
    val diagonal = UInt(4.W)
    val accumulator = Vec(channels, UInt(32.W))
    val partialMagnitude = Vec(channels, UInt(48.W))
    val remainingMagnitude = UInt(48.W)
    val scaleExponent = Vec(channels, SInt(12.W))
  }

  private val valid = RegInit(VecInit(Seq.fill(contexts)(false.B)))
  private val productReady = RegInit(VecInit(Seq.fill(contexts)(false.B)))
  private val boundsReady = RegInit(VecInit(Seq.fill(contexts)(false.B)))
  private val done = RegInit(VecInit(Seq.fill(contexts)(false.B)))
  private val taskBuffer = Reg(Vec(contexts, UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)))
  private val taskContextId = Reg(Vec(contexts, UInt(log2Ceil(parameters.cbru.contexts).W)))
  private val taskPixelIndex = Reg(Vec(contexts, UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)))
  private val taskNextTransmittance = Reg(Vec(contexts, UInt(32.W)))
  private val diagonal = Reg(Vec(contexts, UInt(4.W)))
  private val visibilityIndex = Reg(Vec(contexts, UInt(3.W)))
  private val partial = Reg(Vec(contexts, Vec(channels, UInt(48.W))))
  private val activeChannels = Reg(Vec(contexts, UInt(channels.W)))
  private val results = Reg(Vec(contexts, Vec(channels, UInt(32.W))))
  private val generatedBlocks = Reg(Vec(contexts, Vec(channels, UInt(6.W))))
  private val completedDiagonals = Reg(Vec(contexts, Vec(channels, UInt(4.W))))
  private val visibilitySignificand = Reg(Vec(contexts, UInt(24.W)))
  private val colorSignificand = Reg(Vec(contexts, Vec(channels, UInt(24.W))))
  private val productScaleExponent = Reg(Vec(contexts, Vec(channels, SInt(12.W))))

  private def balancedLeadingZeros(value: UInt): UInt = {
    val width = value.getWidth
    val countBits = log2Ceil(width + 1)

    def search(bits: Seq[Bool], base: Int): (Bool, UInt) = {
      if (bits.length == 1) {
        (bits.head, base.U(countBits.W))
      } else {
        val split = bits.length / 2
        val (upperValid, upperIndex) = search(bits.take(split), base)
        val (lowerValid, lowerIndex) = search(bits.drop(split), base + split)
        val valid = Wire(Bool())
        val index = Wire(UInt(countBits.W))
        valid := upperValid || lowerValid
        index := Mux(upperValid, upperIndex, lowerIndex)
        dontTouch(valid)
        dontTouch(index)
        (valid, index)
      }
    }

    val (valid, count) = search((0 until width).map(offset => value(width - 1 - offset)), 0)
    Mux(valid, count, 0.U(countBits.W))
  }

  private def normalized(value: UInt): (UInt, SInt) = {
    val significand = Cat(value(30, 23) =/= 0.U, value(22, 0))
    val leadingZeros = balancedLeadingZeros(significand)
    val normalizedSignificand = ArithmeticShift.leftTruncate(significand, leadingZeros)
    val effectiveExponent = Mux(value(30, 23) === 0.U, 1.U, value(30, 23))
    val unbiasedExponent = effectiveExponent.zext - leadingZeros.zext - 127.S
    (normalizedSignificand, unbiasedExponent)
  }

  private def balancedPriority(values: Seq[Bool], base: Int = 0): (Bool, UInt) = {
    require(values.nonEmpty)
    if (values.length == 1) {
      (values.head, base.U(contextBits.W))
    } else {
      val split = values.length / 2
      val (leftValid, leftIndex) = balancedPriority(values.take(split), base)
      val (rightValid, rightIndex) = balancedPriority(values.drop(split), base + split)
      val valid = Wire(Bool())
      val index = Wire(UInt(contextBits.W))
      valid := leftValid || rightValid
      index := Mux(leftValid, leftIndex, rightIndex)
      dontTouch(valid)
      dontTouch(index)
      (valid, index)
    }
  }

  private val validMask = valid.asUInt
  private val inputActiveChannels = VecInit((0 until channels).map { channel =>
    io.input.bits.color(channel)(30, 0).orR
  }).asUInt
  private val (outputAvailable, outputContext) = balancedPriority(done.toSeq)
  private val retiringMask = Mux(
    outputAvailable && io.output.ready,
    UIntToOH(outputContext, contexts),
    0.U(contexts.W),
  )
  private val freeMask = ~validMask | retiringMask
  private val (freeContextAvailable, allocatedContext) =
    balancedPriority((0 until contexts).map(freeMask(_)))
  io.input.ready := freeContextAvailable
  io.activeContexts := PopCount(validMask)
  io.busy := validMask.orR

  io.output.valid := outputAvailable
  io.output.bits.buffer := taskBuffer(outputContext)
  io.output.bits.contextId := taskContextId(outputContext)
  io.output.bits.pixelIndex := taskPixelIndex(outputContext)
  io.output.bits.color := results(outputContext)
  io.output.bits.nextTransmittance := taskNextTransmittance(outputContext)
  io.output.bits.generatedBlocks := generatedBlocks(outputContext)
  io.output.bits.completedDiagonals := completedDiagonals(outputContext)

  when(io.input.fire) {
    val (inputVisibilitySignificand, inputVisibilityExponent) =
      normalized(io.input.bits.visibility)
    valid(allocatedContext) := true.B
    productReady(allocatedContext) := inputActiveChannels.orR
    boundsReady(allocatedContext) := false.B
    done(allocatedContext) := !inputActiveChannels.orR
    taskBuffer(allocatedContext) := io.input.bits.buffer
    taskContextId(allocatedContext) := io.input.bits.contextId
    taskPixelIndex(allocatedContext) := io.input.bits.pixelIndex
    taskNextTransmittance(allocatedContext) := io.input.bits.nextTransmittance
    visibilitySignificand(allocatedContext) := inputVisibilitySignificand
    diagonal(allocatedContext) := 0.U
    visibilityIndex(allocatedContext) := 0.U
    activeChannels(allocatedContext) := inputActiveChannels
    for (channel <- 0 until channels) {
      val (inputColorSignificand, inputColorExponent) =
        normalized(io.input.bits.color(channel))
      partial(allocatedContext)(channel) := Mux(
        inputActiveChannels(channel),
        0.U,
        (BigInt(1) << 46).U,
      )
      results(allocatedContext)(channel) := io.input.bits.accumulator(channel)
      generatedBlocks(allocatedContext)(channel) := 0.U
      completedDiagonals(allocatedContext)(channel) := 0.U
      colorSignificand(allocatedContext)(channel) := inputColorSignificand
      productScaleExponent(allocatedContext)(channel) :=
        inputVisibilityExponent +& inputColorExponent - 46.S
      when(io.input.bits.color(channel)(30, 0).orR) {
        assert(!io.input.bits.color(channel)(31))
      }
    }
  }

  /** Exclusive population-count prefix implemented as a shared logarithmic
    * tree. Reusing one tree for every arbitration class avoids elaborating a
    * separate popcount network for every candidate and multiplier slot.
    */
  private def exclusivePrefix(values: Seq[Bool]): Seq[UInt] = {
    val width = log2Ceil(values.length + 1)
    var stage = values.map(value => Cat(0.U((width - 1).W), value))
    var distance = 1
    while (distance < values.length) {
      val previous = stage
      stage = values.indices.map { index =>
        if (index >= distance) {
          previous(index) + previous(index - distance)
        } else {
          previous(index)
        }
      }
      distance *= 2
    }
    values.indices.map { index =>
      if (index == 0) 0.U(width.W) else stage(index - 1)
    }
  }

  /** One-hot selection with an explicit logarithmic OR tree. The stock Mux1H
    * lowering serializes wide OR expressions in emitted SystemVerilog, which
    * creates a misleading and physically poor context-selection path.
    */
  private def balancedOneHot(selectors: Seq[Bool], values: Seq[UInt]): UInt = {
    require(selectors.nonEmpty && selectors.length == values.length)
    require(values.map(_.getWidth).distinct.length == 1)
    var stage = selectors.zip(values).map { case (selector, value) =>
      Mux(selector, value, 0.U(value.getWidth.W))
    }
    while (stage.length > 1) {
      stage = stage.grouped(2).map {
        case Seq(left, right) =>
          val node = Wire(UInt(left.getWidth.W))
          node := left | right
          dontTouch(node)
          node
        case Seq(left)        => left
      }.toSeq
    }
    stage.head
  }

  private val scheduledContextMask = RegInit(0.U(contexts.W))
  private val scheduledActiveChannels = Reg(Vec(contexts, UInt(channels.W)))
  private val scheduledVisibilityIndex = Reg(Vec(contexts, UInt(3.W)))
  private val scheduledDiagonal = Reg(Vec(contexts, UInt(4.W)))

  private val productCandidates = (0 until contexts).map { index =>
    valid(index) && productReady(index)
  }
  private val directContextMapping = contexts * channels == multiplierCount
  private val selectedContext = if (directContextMapping) {
    productCandidates
  } else {
    val categoryThree = (0 until contexts).map { index =>
      productCandidates(index) && PopCount(activeChannels(index)) === 3.U
    }
    val categoryTwo = (0 until contexts).map { index =>
      productCandidates(index) && PopCount(activeChannels(index)) === 2.U
    }
    val categoryOne = (0 until contexts).map { index =>
      productCandidates(index) && PopCount(activeChannels(index)) === 1.U
    }
    val schedulerCountBits = log2Ceil(multiplierCount + 1)
    val categoryThreePrefix = exclusivePrefix(categoryThree)
    val selectedThreeNow = (0 until contexts).map { index =>
      categoryThree(index) && categoryThreePrefix(index) <
        (multiplierCount / 3).U
    }
    val usedByThree = PopCount(VecInit(selectedThreeNow)) * 3.U
    val schedulerRemainingAfterThree = Wire(UInt(schedulerCountBits.W))
    schedulerRemainingAfterThree := multiplierCount.U - usedByThree
    val categoryTwoPrefix = exclusivePrefix(categoryTwo)
    val twoQuota = schedulerRemainingAfterThree >> 1
    val selectedTwoNow = (0 until contexts).map { index =>
      categoryTwo(index) && categoryTwoPrefix(index) < twoQuota
    }
    val usedByTwo = PopCount(VecInit(selectedTwoNow)) << 1
    val schedulerRemainingAfterTwo = Wire(UInt(schedulerCountBits.W))
    schedulerRemainingAfterTwo := schedulerRemainingAfterThree - usedByTwo
    val categoryOnePrefix = exclusivePrefix(categoryOne)
    val selectedOneNow = (0 until contexts).map { index =>
      categoryOne(index) && categoryOnePrefix(index) <
        schedulerRemainingAfterTwo
    }
    (0 until contexts).map { index =>
      selectedThreeNow(index) || selectedTwoNow(index) || selectedOneNow(index)
    }
  }
  private val selectedContextMask = VecInit(selectedContext).asUInt

  scheduledContextMask := selectedContextMask
  /** Capture the current issue descriptor while advancing its live pointer.
    * Descriptor capture keeps arbitration and token compaction in separate
    * cycles, while the advanced context can be selected again immediately.
    */
  for (context <- 0 until contexts) {
    when(selectedContext(context)) {
      val issuedDiagonal = diagonal(context)
      val issuedVisibility = visibilityIndex(context)
      val lastVisibilityIndex = Mux(
        issuedDiagonal < digits.U,
        issuedDiagonal,
        (digits - 1).U,
      )
      scheduledActiveChannels(context) := activeChannels(context)
      scheduledVisibilityIndex(context) := issuedVisibility
      scheduledDiagonal(context) := issuedDiagonal
      when(issuedVisibility === lastVisibilityIndex) {
        if (parameters.mode.bitRendering) {
          productReady(context) := false.B
        } else {
          when(issuedDiagonal === maximumDiagonal.U) {
            productReady(context) := false.B
          }.otherwise {
            val nextDiagonal = issuedDiagonal + 1.U
            diagonal(context) := nextDiagonal
            visibilityIndex(context) := Mux(
              nextDiagonal < digits.U,
              0.U,
              nextDiagonal - (digits - 1).U,
            )
            productReady(context) := true.B
          }
        }
      }.otherwise {
        visibilityIndex(context) := issuedVisibility + 1.U
        productReady(context) := true.B
      }
    }
  }

  private val slotValid = Wire(Vec(multiplierCount, Bool()))
  private val slotContext = Wire(Vec(multiplierCount, UInt(contextBits.W)))
  private val slotChannel = Wire(Vec(multiplierCount, UInt(channelBits.W)))
  private val slotVisibilityIndex = Wire(Vec(multiplierCount, UInt(3.W)))
  private val slotDiagonal = Wire(Vec(multiplierCount, UInt(4.W)))
  private val slotVisibilityDigit = Wire(Vec(multiplierCount, UInt(digitBits.W)))
  private val slotColorDigit = Wire(Vec(multiplierCount, UInt(digitBits.W)))
  if (directContextMapping) {
    for (slot <- 0 until multiplierCount) {
      val context = slot / channels
      val channel = slot % channels
      val visibilityDigits = VecInit((0 until digits).map { index =>
        visibilitySignificand(context)(
          23 - index * digitBits,
          20 - index * digitBits,
        )
      })
      val colorDigits = VecInit((0 until digits).map { index =>
        colorSignificand(context)(channel)(
          23 - index * digitBits,
          20 - index * digitBits,
        )
      })
      val colorIndex = (
        scheduledDiagonal(context) - scheduledVisibilityIndex(context)
      )(log2Ceil(digits) - 1, 0)
      slotValid(slot) := scheduledContextMask(context) &&
        scheduledActiveChannels(context)(channel)
      slotContext(slot) := context.U
      slotChannel(slot) := channel.U
      slotVisibilityIndex(slot) := scheduledVisibilityIndex(context)
      slotDiagonal(slot) := scheduledDiagonal(context)
      slotVisibilityDigit(slot) :=
        visibilityDigits(scheduledVisibilityIndex(context))
      slotColorDigit(slot) := colorDigits(colorIndex)
    }
  } else {
    /** Flatten the selected contexts into one RGB-token stream. The prefix
      * rank assigns each live channel to exactly one multiplier slot.
      */
    val candidateValid = (0 until contexts).flatMap { context =>
      (0 until channels).map { channel =>
        scheduledContextMask(context) && scheduledActiveChannels(context)(channel)
      }
    }
    val candidateContext = (0 until contexts).flatMap { context =>
      Seq.fill(channels)(context.U(contextBits.W))
    }
    val candidateChannel = (0 until contexts).flatMap { _ =>
      (0 until channels).map(_.U(channelBits.W))
    }
    val candidateVisibilityIndex = (0 until contexts).flatMap { context =>
      Seq.fill(channels)(scheduledVisibilityIndex(context))
    }
    val candidateDiagonal = (0 until contexts).flatMap { context =>
      Seq.fill(channels)(scheduledDiagonal(context))
    }
    val candidateVisibilityDigit = (0 until contexts).flatMap { context =>
      val visibilityDigits = VecInit((0 until digits).map { index =>
        visibilitySignificand(context)(
          23 - index * digitBits,
          20 - index * digitBits,
        )
      })
      Seq.fill(channels)(visibilityDigits(scheduledVisibilityIndex(context)))
    }
    val candidateColorDigit = (0 until contexts).flatMap { context =>
      val colorIndex = (
        scheduledDiagonal(context) - scheduledVisibilityIndex(context)
      )(log2Ceil(digits) - 1, 0)
      (0 until channels).map { channel =>
        val colorDigits = VecInit((0 until digits).map { index =>
          colorSignificand(context)(channel)(
            23 - index * digitBits,
            20 - index * digitBits,
          )
        })
        colorDigits(colorIndex)
      }
    }
    val candidatePrefix = exclusivePrefix(candidateValid)
    for (slot <- 0 until multiplierCount) {
      val selectedCandidate = candidateValid.indices.map { candidate =>
        candidateValid(candidate) && candidatePrefix(candidate) === slot.U
      }
      slotValid(slot) := VecInit(selectedCandidate).asUInt.orR
      slotContext(slot) := balancedOneHot(selectedCandidate, candidateContext)
      slotChannel(slot) := balancedOneHot(selectedCandidate, candidateChannel)
      slotVisibilityIndex(slot) := balancedOneHot(
        selectedCandidate,
        candidateVisibilityIndex,
      )
      slotDiagonal(slot) := balancedOneHot(selectedCandidate, candidateDiagonal)
      slotVisibilityDigit(slot) := balancedOneHot(
        selectedCandidate,
        candidateVisibilityDigit,
      )
      slotColorDigit(slot) := balancedOneHot(
        selectedCandidate,
        candidateColorDigit,
      )
    }
    assert(PopCount(slotValid) === PopCount(VecInit(candidateValid)))
  }

  private val compactedValid = RegInit(VecInit(Seq.fill(multiplierCount)(false.B)))
  private val compactedContext = Reg(Vec(multiplierCount, UInt(contextBits.W)))
  private val compactedChannel = Reg(Vec(multiplierCount, UInt(channelBits.W)))
  private val compactedVisibilityIndex = Reg(Vec(multiplierCount, UInt(3.W)))
  private val compactedDiagonal = Reg(Vec(multiplierCount, UInt(4.W)))
  private val compactedVisibilityDigit = Reg(Vec(multiplierCount, UInt(digitBits.W)))
  private val compactedColorDigit = Reg(Vec(multiplierCount, UInt(digitBits.W)))
  private val compactedContextMask = RegInit(0.U(contexts.W))
  compactedValid := slotValid
  compactedContext := slotContext
  compactedChannel := slotChannel
  compactedVisibilityIndex := slotVisibilityIndex
  compactedDiagonal := slotDiagonal
  compactedVisibilityDigit := slotVisibilityDigit
  compactedColorDigit := slotColorDigit
  compactedContextMask := scheduledContextMask

  // Keep the multiplier pipeline at its native 4x4 -> 8-bit width. The
  // diagonal weight is applied only after the compacted token reaches its
  // destination context, avoiding 48-bit product buses through the CPC.
  private val slotProduct = Wire(Vec(multiplierCount, UInt(8.W)))
  for (slot <- 0 until multiplierCount) {
    val digitProduct = compactedVisibilityDigit(slot) * compactedColorDigit(slot)
    slotProduct(slot) := Mux(compactedValid(slot), digitProduct, 0.U)
  }

  private val issuedValid = RegInit(VecInit(Seq.fill(multiplierCount)(false.B)))
  private val issuedContext = Reg(Vec(multiplierCount, UInt(contextBits.W)))
  private val issuedChannel = Reg(Vec(multiplierCount, UInt(channelBits.W)))
  private val issuedVisibilityIndex = Reg(Vec(multiplierCount, UInt(3.W)))
  private val issuedDiagonal = Reg(Vec(multiplierCount, UInt(4.W)))
  private val issuedProduct = Reg(Vec(multiplierCount, UInt(8.W)))
  private val issuedContextMask = RegInit(0.U(contexts.W))
  issuedValid := compactedValid
  issuedContext := compactedContext
  issuedChannel := compactedChannel
  issuedVisibilityIndex := compactedVisibilityIndex
  issuedDiagonal := compactedDiagonal
  issuedProduct := slotProduct
  issuedContextMask := compactedContextMask

  for (context <- 0 until contexts) {
    when(issuedContextMask(context)) {
      val contextSlots = (0 until multiplierCount).map { slot =>
        issuedValid(slot) && issuedContext(slot) === context.U
      }
      val issuedVisibility = balancedOneHot(contextSlots, issuedVisibilityIndex.toSeq)
      val issuedDiagonalIndex = balancedOneHot(contextSlots, issuedDiagonal.toSeq)
      val lastVisibilityIndex = Mux(
        issuedDiagonalIndex < digits.U,
        issuedDiagonalIndex,
        (digits - 1).U,
      )
      for (channel <- 0 until channels) {
        val matches = (0 until multiplierCount).map { slot =>
          issuedValid(slot) && issuedContext(slot) === context.U &&
            issuedChannel(slot) === channel.U
        }
        when(VecInit(matches).asUInt.orR) {
          val product = balancedOneHot(matches, issuedProduct.toSeq)
          val productShift = digitBits.U *
            (maximumDiagonal.U - issuedDiagonalIndex)
          val weightedProduct = (product << productShift)(47, 0)
          partial(context)(channel) :=
            partial(context)(channel) + weightedProduct
          generatedBlocks(context)(channel) := generatedBlocks(context)(channel) + 1.U
        }
      }
      when(issuedVisibility === lastVisibilityIndex) {
        for (channel <- 0 until channels) {
          when(activeChannels(context)(channel)) {
            completedDiagonals(context)(channel) :=
              completedDiagonals(context)(channel) + 1.U
          }
        }
        if (parameters.mode.bitRendering) {
          productReady(context) := false.B
          boundsReady(context) := true.B
        } else {
          when(issuedDiagonalIndex === maximumDiagonal.U) {
            productReady(context) := false.B
            boundsReady(context) := true.B
          }
        }
      }
    }
  }

  private val remainingBoundValues = (0 to maximumDiagonal).map { completed =>
    val bound = (for {
      visibility <- 0 until digits
      color <- 0 until digits
      if visibility + color > completed
    } yield {
      BigInt((1 << digitBits) - 1).pow(2) <<
        (digitBits * (2 * (digits - 1) - visibility - color))
    }).sum
    bound
  }
  private val remainingBounds = VecInit(remainingBoundValues.map(_.U(48.W)))
  private val remainingBoundExponents = VecInit(remainingBoundValues.map { bound =>
    (if (bound == 0) -4096 else bound.bitLength - 1).S(13.W)
  })

  private val boundCandidates = (0 until contexts).map { index =>
    valid(index) && boundsReady(index) && !done(index)
  }
  private val boundCandidatePrefix = exclusivePrefix(boundCandidates)
  private val checkerSelected = Seq.tabulate(checkerLanes, contexts) { (lane, context) =>
    boundCandidates(context) && boundCandidatePrefix(context) === lane.U
  }
  private val checkerValid = Wire(Vec(checkerLanes, Bool()))
  private val checkerContext = Wire(Vec(checkerLanes, UInt(contextBits.W)))
  private val definitelyOpen = Wire(Vec(checkerLanes, Bool()))
  private val exactGrant = Wire(Vec(checkerLanes, Bool()))
  private val exactIssue = Reg(new CheckerIssue)
  private val exactIssueMask = RegInit(0.U(channels.W))
  private val exactIssueBusy = RegInit(false.B)
  private val exactIssueFinishes = exactIssueBusy &&
    PopCount(exactIssueMask) <= exactCheckerLanes.U
  private val canAcceptExactIssue = !exactIssueBusy || exactIssueFinishes
  private val intervalChecker = Seq.fill(exactCheckerLanes)(
    Module(new Fp32ClampedPositiveIntervalPipeline),
  )

  private var earlierExactCandidate = false.B
  for (lane <- 0 until checkerLanes) {
    checkerValid(lane) := VecInit(checkerSelected(lane)).asUInt.orR
    checkerContext(lane) := balancedOneHot(
      checkerSelected(lane),
      (0 until contexts).map(_.U(contextBits.W)),
    )
    val context = checkerContext(lane)
    val remainingMagnitude = remainingBounds(diagonal(context))
    val remainingBoundExponent = remainingBoundExponents(diagonal(context))
    val channelDefinitelyOpen = Wire(Vec(channels, Bool()))
    for (channel <- 0 until channels) {
      val scaleExponent = productScaleExponent(context)(channel)
      val accumulator = results(context)(channel)
      val accumulatorZero = !accumulator(30, 0).orR
      val accumulatorExponent = accumulator(30, 23).zext - 127.S
      val productUpperExponent = scaleExponent + 47.S
      val maximumUpperExponent = Mux(
        accumulatorZero || productUpperExponent >= accumulatorExponent,
        productUpperExponent,
        accumulatorExponent,
      ) + 1.S
      val remainingExponent = scaleExponent + remainingBoundExponent
      val remainingFits = remainingMagnitude <= ~partial(context)(channel)
      val active = activeChannels(context)(channel)
      channelDefinitelyOpen(channel) := !active || (
        remainingMagnitude.orR && remainingFits &&
          maximumUpperExponent >= (-126).S &&
          maximumUpperExponent <= 127.S &&
          remainingExponent >= maximumUpperExponent - 22.S
      )
    }
    definitelyOpen(lane) := channelDefinitelyOpen.asUInt.andR
    val exactCandidate = checkerValid(lane) && !definitelyOpen(lane) &&
      canAcceptExactIssue
    exactGrant(lane) := exactCandidate && !earlierExactCandidate
    earlierExactCandidate = earlierExactCandidate || exactCandidate

    when(checkerValid(lane) && definitelyOpen(lane)) {
      boundsReady(context) := false.B
      val nextDiagonal = diagonal(context) + 1.U
      diagonal(context) := nextDiagonal
      visibilityIndex(context) := Mux(
        nextDiagonal < digits.U,
        0.U,
        nextDiagonal - (digits - 1).U,
      )
      productReady(context) := true.B
    }
  }

  private val exactGrantValid = exactGrant.asUInt.orR
  private val exactGrantContext = balancedOneHot(
    exactGrant.toSeq,
    checkerContext.toSeq,
  )

  private val issuePrefix = exclusivePrefix(
    (0 until channels).map(exactIssueMask(_)),
  )
  private val exactChannelSelected = Seq.tabulate(exactCheckerLanes, channels) {
    (lane, channel) =>
      exactIssueBusy && exactIssueMask(channel) && issuePrefix(channel) === lane.U
  }
  private val exactChannelValid = Wire(Vec(exactCheckerLanes, Bool()))
  private val exactChannel = Wire(Vec(exactCheckerLanes, UInt(channelBits.W)))
  for (lane <- 0 until exactCheckerLanes) {
    exactChannelValid(lane) := VecInit(exactChannelSelected(lane)).asUInt.orR
    exactChannel(lane) := balancedOneHot(
      exactChannelSelected(lane),
      (0 until channels).map(_.U(channelBits.W)),
    )
  }
  private val issuedChannelMask = (0 until exactCheckerLanes).map { lane =>
    Mux(
      exactChannelValid(lane),
      UIntToOH(exactChannel(lane), channels),
      0.U,
    )
  }.reduce(_ | _)
  private val remainingExactChannels = exactIssueMask & ~issuedChannelMask
  private val exactChannelIsLast = Wire(Vec(exactCheckerLanes, Bool()))
  for (lane <- 0 until exactCheckerLanes) {
    exactChannelIsLast(lane) := exactChannelValid(lane) &&
      remainingExactChannels === 0.U &&
      !(lane + 1 until exactCheckerLanes).map(exactChannelValid(_)).foldLeft(false.B)(_ || _)
  }

  when(exactIssueBusy) {
    exactIssueMask := remainingExactChannels
    when(remainingExactChannels === 0.U) {
      exactIssueBusy := false.B
    }
  }
  when(exactGrantValid) {
    exactIssue.context := exactGrantContext
    exactIssue.diagonal := diagonal(exactGrantContext)
    exactIssue.remainingMagnitude := remainingBounds(diagonal(exactGrantContext))
    exactIssueMask := activeChannels(exactGrantContext)
    exactIssueBusy := true.B
    boundsReady(exactGrantContext) := false.B
    for (channel <- 0 until channels) {
      exactIssue.accumulator(channel) := results(exactGrantContext)(channel)
      exactIssue.partialMagnitude(channel) := partial(exactGrantContext)(channel)
      exactIssue.scaleExponent(channel) :=
        productScaleExponent(exactGrantContext)(channel)
    }
  }
  private val completedContext = Wire(Vec(exactCheckerLanes, UInt(contextBits.W)))
  private val completedDiagonal = Wire(Vec(exactCheckerLanes, UInt(4.W)))
  private val completedChannel = Wire(Vec(exactCheckerLanes, UInt(channelBits.W)))
  private val completedLast = Wire(Vec(exactCheckerLanes, Bool()))
  for (lane <- 0 until exactCheckerLanes) {
    val channel = exactChannel(lane)
    intervalChecker(lane).io.inputValid := exactChannelValid(lane)
    intervalChecker(lane).io.accumulator := exactIssue.accumulator(channel)
    intervalChecker(lane).io.partialMagnitude := exactIssue.partialMagnitude(channel)
    intervalChecker(lane).io.remainingMagnitude := exactIssue.remainingMagnitude
    intervalChecker(lane).io.scaleExponent := exactIssue.scaleExponent(channel)
    completedContext(lane) := ShiftRegister(
      exactIssue.context,
      Fp32PipelineLatency.PositiveInterval,
    )
    completedDiagonal(lane) := ShiftRegister(
      exactIssue.diagonal,
      Fp32PipelineLatency.PositiveInterval,
    )
    completedChannel(lane) := ShiftRegister(
      exactChannel(lane),
      Fp32PipelineLatency.PositiveInterval,
    )
    completedLast(lane) := ShiftRegister(
      exactChannelIsLast(lane),
      Fp32PipelineLatency.PositiveInterval,
    )
  }

  for (context <- 0 until contexts) {
    var nextActive = activeChannels(context)
    var contextHasOutput = false.B
    var contextHasLast = false.B
    var completedContextDiagonal = diagonal(context)
    for (lane <- 0 until exactCheckerLanes) {
      val matches = intervalChecker(lane).io.outputValid &&
        completedContext(lane) === context.U
      val channel = completedChannel(lane)
      val intervalClosed = intervalChecker(lane).io.intervalClosed
      val forceExact = completedDiagonal(lane) === maximumDiagonal.U
      nextActive = Mux(
        matches && (intervalClosed || forceExact),
        nextActive & ~UIntToOH(channel, channels),
        nextActive,
      )
      contextHasOutput = contextHasOutput || matches
      contextHasLast = contextHasLast || (matches && completedLast(lane))
      completedContextDiagonal = Mux(matches, completedDiagonal(lane), completedContextDiagonal)
      when(matches && intervalClosed) {
        results(context)(channel) := intervalChecker(lane).io.result
      }
      when(matches && forceExact) {
        assert(intervalClosed)
      }
    }
    when(contextHasOutput) {
      activeChannels(context) := nextActive
    }
    when(contextHasLast) {
      when(!nextActive.orR) {
        done(context) := true.B
      }.otherwise {
        val nextDiagonal = completedContextDiagonal + 1.U
        diagonal(context) := nextDiagonal
        visibilityIndex(context) := Mux(
          nextDiagonal < digits.U,
          0.U,
          nextDiagonal - (digits - 1).U,
        )
        productReady(context) := true.B
      }
    }
  }

  private val retiringContextReused = io.input.fire &&
    allocatedContext === outputContext
  when(io.output.fire && !retiringContextReused) {
    valid(outputContext) := false.B
    productReady(outputContext) := false.B
    boundsReady(outputContext) := false.B
    done(outputContext) := false.B
  }
}
