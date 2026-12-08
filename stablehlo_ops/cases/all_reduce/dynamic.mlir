module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<?x2xi32>) -> tensor<?x2xi32> {
    %result = "stablehlo.all_reduce"(%input) ({
    ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<i32>
      stablehlo.return %sum : tensor<i32>
    }) {
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x2xi32>) -> tensor<?x2xi32>
    return %result : tensor<?x2xi32>
  }
}
