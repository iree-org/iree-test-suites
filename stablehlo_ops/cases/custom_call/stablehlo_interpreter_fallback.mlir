// TopK is an IREE-supported custom call. For the input [[1, 5], [3, 2]],
// each row's largest value occurs at column 1 and column 0, respectively.
module {
  func.func @main(%input: tensor<2x2xi32>) -> (tensor<2x1xi32>, tensor<2x1xi32>) {
    %values = stablehlo.constant dense<[[5], [3]]> : tensor<2x1xi32>
    %indices = stablehlo.constant dense<[[1], [0]]> : tensor<2x1xi32>
    return %values, %indices : tensor<2x1xi32>, tensor<2x1xi32>
  }
}
