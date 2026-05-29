using NeuralNet.Core.Models;
using NeuralNet.Core.Serialization;

namespace NeuralNet.Core.Layers
{
    public class MaxPooling2DLayer : ILayer
    {
        int poolSize, stride, rows, cols;

        (int row, int col)[,,] maxIndices;


        public MaxPooling2DLayer(int poolSize, int stride)
        {
            if (poolSize <= 0)
                throw new ArgumentException("poolSize must be >= 1");

            if (stride <= 0)
                throw new ArgumentException("stride must be >= 1");

            this.poolSize   = poolSize;
            this.stride     = stride;
        }
        public object Backward(object gradOutput)
        {
            if (gradOutput is not double[,,] grad)
                throw new NotSupportedException("MaxPooling2D Backward expects 3D array.");

            int channels    = grad.GetLength(0);
            int outRows     = grad.GetLength(1);
            int outCols     = grad.GetLength(2);

            double[,,]  gradInput  = new double[channels, this.rows, this.cols];
            
            for (int channel = 0; channel < channels; channel++)
            {
                for (int row = 0; row < outRows; row++)
                {
                    for (int col = 0; col < outCols; col++)
                    {
                        var (maxRow, maxCol) = maxIndices[channel, row, col];
                        gradInput[channel, maxRow, maxCol] += grad[channel, row, col];
                    }
                }
            }

            return gradInput;
        }

        public object Forward(object input)
        {
            if (input is not double[,,] input3D)
                throw new NotSupportedException("MaxPooling2D Layer expects 3D array.");

            this.rows = input3D.GetLength(1);
            this.cols = input3D.GetLength(2);


            if (rows < poolSize || cols < poolSize)
                throw new InvalidOperationException("Input is smaller than pooling window.");


            int outRows = (rows - poolSize) / stride + 1;
            int outCols = (cols - poolSize) / stride + 1;

            double[,,]  output          = new double[input3D.GetLength(0), outRows, outCols];
                        this.maxIndices = new (int row, int col)[input3D.GetLength(0), outRows, outCols];

            for (int channel = 0; channel < input3D.GetLength(0); channel++)
            {
                for (int row = 0; row < outRows; row++)
                {
                    for (int col = 0; col < outCols; col++)
                    {
                        double maxVal = double.NegativeInfinity;
                        for (int i = 0; i < poolSize; i++)
                        {
                            for (int j = 0; j < poolSize; j++)
                            {
                                int inRow = row * stride + i;
                                int inCol = col * stride + j;
                                double candidate = input3D[channel, inRow, inCol];

                                 if (candidate > maxVal)
                                 {
                                    maxVal = candidate;
                                    this.maxIndices[channel, row, col] = (inRow, inCol);
                                 }
                            }
                        }
                        output[channel, row, col] = maxVal;
                    }
                }
            }

            return output;
        }

        public LayerModel ToModel()
        {
            return new MaxPooling2DLayerModel
            {
                Type        = "MaxPooling2D",
                PoolSize    = this.poolSize,
                Stride      = this.stride
            };
        }
        public static MaxPooling2DLayer FromModel(MaxPooling2DLayerModel model)
        {
            MaxPooling2DLayer layer = new MaxPooling2DLayer(model.PoolSize, model.Stride);

            return layer;
        }

        public void Update(double learningRate)
        {
            // MaxPooling2D has no trainable parameters
        }
    }
}
