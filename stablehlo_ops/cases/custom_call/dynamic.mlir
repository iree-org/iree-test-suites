module {
  func.func @main(%input: tensor<?x2xi32>) -> (tensor<?x1xi32>, tensor<?x1xi32>) {
    %values, %indices = stablehlo.custom_call @TopK(%input) {called_computations = [@greater]} : (tensor<?x2xi32>) -> (tensor<?x1xi32>, tensor<?x1xi32>)
    return %values, %indices : tensor<?x1xi32>, tensor<?x1xi32>
  }

  func.func private @greater(%lhs: tensor<i32>, %rhs: tensor<i32>) -> tensor<i1> {
    %result = stablehlo.compare GT, %lhs, %rhs : (tensor<i32>, tensor<i32>) -> tensor<i1>
    return %result : tensor<i1>
  }
}
