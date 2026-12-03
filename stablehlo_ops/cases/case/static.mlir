module {
  func.func @main(%index: tensor<i32>, %input: tensor<3xi32>) -> tensor<3xi32> {
    %result = "stablehlo.case"(%index) ({
      stablehlo.return %input : tensor<3xi32>
    }, {
      %negative = stablehlo.negate %input : tensor<3xi32>
      stablehlo.return %negative : tensor<3xi32>
    }, {
      %double = stablehlo.add %input, %input : tensor<3xi32>
      stablehlo.return %double : tensor<3xi32>
    }) : (tensor<i32>) -> tensor<3xi32>
    return %result : tensor<3xi32>
  }
}
