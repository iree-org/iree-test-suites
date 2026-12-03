module {
  func.func @main(%predicate: tensor<i1>, %input: tensor<3xi32>) -> tensor<3xi32> {
    %result = "stablehlo.if"(%predicate) ({
      %negative = stablehlo.negate %input : tensor<3xi32>
      stablehlo.return %negative : tensor<3xi32>
    }, {
      stablehlo.return %input : tensor<3xi32>
    }) : (tensor<i1>) -> tensor<3xi32>
    return %result : tensor<3xi32>
  }
}
