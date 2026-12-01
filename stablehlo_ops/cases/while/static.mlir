module {
  func.func @main(%count: tensor<i32>, %input: tensor<3xi32>) -> tensor<3xi32> {
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %result:2 = stablehlo.while(%remaining = %count, %value = %input) : tensor<i32>, tensor<3xi32>
    cond {
      %keep_going = stablehlo.compare GT, %remaining, %zero : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %keep_going : tensor<i1>
    } do {
      %next = stablehlo.subtract %remaining, %one : tensor<i32>
      %double = stablehlo.add %value, %value : tensor<3xi32>
      stablehlo.return %next, %double : tensor<i32>, tensor<3xi32>
    }
    return %result#1 : tensor<3xi32>
  }
}
