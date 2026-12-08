module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %result = "stablehlo.collective_permute"(%input) {
      source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>
    } : (tensor<2x2xi32>) -> tensor<2x2xi32>
    return %result : tensor<2x2xi32>
  }
}
