module attributes {mhlo.num_replicas = 2 : i32} {
  func.func @main(%input: tensor<?x2xi32>) -> tensor<?x1xi32> {
    %result = "stablehlo.all_to_all"(%input) {
      split_dimension = 1 : i64,
      concat_dimension = 0 : i64,
      split_count = 2 : i64,
      replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
    } : (tensor<?x2xi32>) -> tensor<?x1xi32>
    return %result : tensor<?x1xi32>
  }
}
