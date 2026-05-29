using NeuralNet.Core.Models;

namespace NeuralNet.Core.Layers
{
    public class GAPLayer : ILayer
    {
        int filters, rows, cols;
        public object Backward(object gradOutput)
        {
            if (gradOutput is not double[] grad)
                throw new NotSupportedException("GAP Backward expects 1D gradient.");

            double[,,]  gradInput  = new double[this.filters, this.rows, this.cols];

            for (int filter = 0; filter < filters; filter++)
            {
                double gradValue = grad[filter] / (rows * cols);
                for (int row = 0; row < rows; row++)
                {
                    for (int col = 0; col < cols; col++)
                    {
                        gradInput[filter, row, col] = gradValue;
                    }
                }
            }

            return gradInput;
        }

        public object Forward(object input)
        {
            if (input is not double[,,] input3D)
                throw new NotSupportedException("GAP Layer expects 3D array.");

            this.filters = input3D.GetLength(0);
            this.rows    = input3D.GetLength(1);
            this.cols    = input3D.GetLength(2);

            double[] output = new double[filters];

            for (int filter = 0; filter < filters; filter++)
            {
                double sum = 0.0;
                for (int row = 0; row < rows; row++)
                {
                    for (int col = 0; col < cols; col++)
                    {
                        sum += input3D[filter, row, col];
                    }
                }
                output[filter] = sum / (rows * cols);
            }

            return output;
        }

        public LayerModel ToModel()
        {
            return new LayerModel
            {
                Type = "GAP"
            };
        }

        public void Update(double learningRate)
        {
            // GAP has no trainable parameters
        }
    }
}
