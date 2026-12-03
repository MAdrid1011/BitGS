// Sequential timing abstractions used only by the Yosys structural-depth gate.
// Production RTL is always emitted from the Chisel arithmetic implementations.
module Fp32AddPipeline(
  input         clock,
                reset,
                io_inputValid,
  input  [31:0] io_left,
                io_right,
  output reg    io_outputValid,
  output reg [31:0] io_result
);
  always @(posedge clock) begin
    if (reset) begin
      io_outputValid <= 1'b0;
      io_result <= 32'b0;
    end else begin
      io_outputValid <= io_inputValid;
      if (io_inputValid)
        io_result <= io_left ^ io_right;
    end
  end
endmodule

module Fp32FmaPipeline(
  input         clock,
                reset,
                io_inputValid,
  input  [31:0] io_accumulator,
                io_left,
                io_right,
  output reg    io_outputValid,
  output reg [31:0] io_result
);
  always @(posedge clock) begin
    if (reset) begin
      io_outputValid <= 1'b0;
      io_result <= 32'b0;
    end else begin
      io_outputValid <= io_inputValid;
      if (io_inputValid)
        io_result <= io_accumulator ^ io_left ^ io_right;
    end
  end
endmodule

module Fp32ScaledUInt48AddPipeline(
  input         clock,
                reset,
                io_inputValid,
  input  [31:0] io_accumulator,
  input  [47:0] io_magnitude,
  input  [11:0] io_scaleExponent,
  input         io_sign,
  output reg    io_outputValid,
  output reg [31:0] io_result
);
  always @(posedge clock) begin
    if (reset) begin
      io_outputValid <= 1'b0;
      io_result <= 32'b0;
    end else begin
      io_outputValid <= io_inputValid;
      if (io_inputValid)
        io_result <= io_accumulator ^ io_magnitude[31:0] ^
          {20'b0, io_scaleExponent} ^ {31'b0, io_sign};
    end
  end
endmodule

module Fp32ClampedPositiveIntervalPipeline(
  input         clock,
                reset,
                io_inputValid,
  input  [31:0] io_accumulator,
  input  [47:0] io_partialMagnitude,
                io_remainingMagnitude,
  input  [11:0] io_scaleExponent,
  output reg    io_outputValid,
  output reg [31:0] io_result,
  output reg    io_intervalClosed
);
  always @(posedge clock) begin
    if (reset) begin
      io_outputValid <= 1'b0;
      io_result <= 32'b0;
      io_intervalClosed <= 1'b0;
    end else begin
      io_outputValid <= io_inputValid;
      if (io_inputValid) begin
        io_result <= io_accumulator ^ io_partialMagnitude[31:0] ^
          io_remainingMagnitude[31:0] ^ {20'b0, io_scaleExponent};
        io_intervalClosed <=
          io_partialMagnitude[47:32] == io_remainingMagnitude[47:32];
      end
    end
  end
endmodule
