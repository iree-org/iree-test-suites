module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<2x2xi32>) -> tensor<2x1xi32> {
    %result = "stablehlo.reduce_scatter"(%input) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {
      scatter_dimension = 1 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<2x2xi32>) -> tensor<2x1xi32>
    return %result : tensor<2x1xi32>
  }
}
