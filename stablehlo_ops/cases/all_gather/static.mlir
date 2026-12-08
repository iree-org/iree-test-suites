module {
  func.func @main(%input: tensor<2x2xi32>) -> tensor<2x8xi32> {
    %result = "stablehlo.all_gather"(%input) {
      all_gather_dim = 1 : i64,
      replica_groups = dense<[[0, 1, 2]]> : tensor<1x3xi64>
    } : (tensor<2x2xi32>) -> tensor<2x8xi32>
    return %result : tensor<2x8xi32>
  }
}
