module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %result = "stablehlo.collective_broadcast"(%input) {
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x2xi32>) -> tensor<2x2xi32>
    return %result : tensor<2x2xi32>
  }
}
