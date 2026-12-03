module {
  func.func @main(%real: tensor<4xf32>, %imag: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %input = stablehlo.complex %real, %imag : tensor<4xcomplex<f32>>
    %spectrum = stablehlo.fft %input, type = FFT, length = [4] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
    %re = stablehlo.real %spectrum : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
    %im = stablehlo.imag %spectrum : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
    return %re, %im : tensor<4xf32>, tensor<4xf32>
  }
}
