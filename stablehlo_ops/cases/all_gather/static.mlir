module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<2x2xi32>) -> tensor<2x4xi32> {
    %result = "stablehlo.all_gather"(%input) {
      all_gather_dim = 1 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x2xi32>) -> tensor<2x4xi32>
    return %result : tensor<2x4xi32>
  }
}
