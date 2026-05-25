using NeuralNet.Core.Models;

namespace NeuralNet.Core.Layers
{
    public class ConvolutionalLayer : ILayer
    {
        double[,,,]     weights, gradsWeights;
        double[,,]      lastInput, preActivations;
        double[]        bias, gradsBias;
        int             numFilters, inputChannels, filterHeight, filterWidth, stride, inputHeight, inputWidth;
        private static readonly Random rand = new Random();
        public ConvolutionalLayer(int inputChannels, int numFilters,  int filterHeight, int filterWidth, int stride)
        {
            this.numFilters         = numFilters;
            this.inputChannels      = inputChannels;
            this.filterWidth        = filterWidth;
            this.filterHeight       = filterHeight;
            this.stride             = stride;

            this.weights = new double[numFilters, inputChannels, filterHeight, filterWidth];
            this.bias    = new double[numFilters];

            double std = Math.Sqrt(2.0 / (inputChannels * filterHeight * filterWidth) );

            for(int filter = 0; filter < numFilters; filter++)
            {
                this.bias[filter] = 0.0;
                for (int channel = 0; channel < inputChannels; channel++)
                {
                    for (int row = 0; row < filterHeight; row++)
                    {
                        for (int col = 0; col < filterWidth; col++)
                        {
                            this.weights[filter, channel, row, col] = NextGaussian() * std;
                        }
                    }
                }
            }
        }

        public object Backward(object gradOutput)
        {
            double[,,] gradsPreActivation = (double[,,])gradOutput;
            gradsWeights = new double[numFilters, inputChannels, filterHeight, filterWidth];
            gradsBias = new double[numFilters];


            int height_out  = gradsPreActivation.GetLength(1);
            int width_out   = gradsPreActivation.GetLength(2);


            for (int filter = 0;filter < numFilters; filter++)
            {
                for (int channel = 0; channel < inputChannels; channel++)
                {
                    for (int row = 0; row < filterHeight; row++)
                    {
                        for (int col = 0; col < filterWidth; col++)
                        {
                            double sum = 0.0;
                            for (int outRow = 0; outRow < height_out; outRow++)
                            {
                                for (int outCol = 0; outCol < width_out; outCol++)
                                {
                                    int inRow = outRow * stride + row;
                                    int inCol = outCol * stride + col;

                                    if(inRow >= 0 && inRow < this.inputHeight && inCol >= 0 && inCol < this.inputWidth)
                                    {
                                        sum += lastInput[channel, inRow, inCol] * gradsPreActivation[filter, outRow, outCol];
                                    }
                                }
                            }
                            gradsWeights[filter, channel, row, col] = sum;
                        }
                    }
                }
            }

            for(int filter = 0; filter < numFilters; filter++)
            {
                double biasSum = 0.0;

                for(int outRow = 0; outRow < height_out; outRow++)
                {
                    for(int outCol = 0; outCol < width_out; outCol++)
                    {
                        biasSum += gradsPreActivation[filter, outRow, outCol];
                    }
                }
                gradsBias[filter] = biasSum;
            }

            return CalculateGradsInput(gradsPreActivation); 
        }

        private double[,,] CalculateGradsInput(double[,,] gradsPreActivation)
        {
            int         heightOut   = gradsPreActivation.GetLength(1);
            int         widthOut    = gradsPreActivation.GetLength(2);
            double[,,]  gradsInput  = new double[inputChannels, inputHeight, inputWidth];


            for (int filter = 0; filter < numFilters; filter++)
            {
                for(int outRow = 0; outRow < heightOut; outRow++) 
                { 
                    for(int outCol = 0; outCol < widthOut; outCol++)
                    {
                        double grad = gradsPreActivation[filter, outRow, outCol];

                        int baseRow = outRow * stride;
                        int baseCol = outCol * stride;

                        for (int channel = 0; channel < inputChannels; channel++)
                        {
                            for (int filterRow = 0; filterRow < filterHeight; filterRow++)
                            {
                                for (int filterCol = 0; filterCol < filterWidth; filterCol++)
                                {
                                    int inRow = baseRow + filterRow;
                                    int inCol = baseCol + filterCol;


                                    if (inRow >= 0 && inRow < inputHeight && inCol >= 0 && inCol < inputWidth)
                                    {
                                        gradsInput[channel, inRow, inCol] += weights[filter, channel, filterRow, filterCol] * grad;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return gradsInput;
        }

        public object Forward(object input)
        {
            if (input is not double[,,] input3D)
                throw new NotSupportedException("Convolutional Layer expects 3D array.");

            this.lastInput      = input3D;
            this.inputHeight    = input3D.GetLength(1);
            this.inputWidth     = input3D.GetLength(2);
            

            int height_out;
            int width_out;
            if (stride <= 0)
            {
                throw new ArgumentException("Stride must be >= 1");
            }
            else
            {
                height_out  = (int)Math.Ceiling((double)inputHeight / stride);
                width_out   = (int)Math.Ceiling((double)inputWidth / stride);
            }

            this.preActivations = new double[this.numFilters, height_out, width_out];

            for (int filter = 0; filter < this.numFilters; filter++)
            {
                for (int outRow = 0; outRow < height_out; outRow++)
                {
                    for (int outCol = 0; outCol < width_out; outCol++)
                    {
                        preActivations[filter, outRow, outCol] = ApplyFilterAt(input3D, filter, outRow * stride, outCol * stride) + bias[filter];
                    }
                }
            }

            return preActivations;
        }

        private double ApplyFilterAt(double[,,] input3D, int filter, int x, int y)
        {
            double      sum = 0.0;

            for (int channel = 0; channel < this.inputChannels; channel++)
            {
                for(int row = 0; row < this.filterHeight; row++)
                {
                    for(int col = 0; col < this.filterWidth; col++)
                    {
                        if(row + x >= 0 && row + x < this.inputHeight && col + y >= 0 && col + y < this.inputWidth)
                        {
                            sum += input3D[channel, row + x, col + y] * this.weights[filter, channel, row, col];
                        }
                    }
                }
            }

            return sum;
        }

        public void Update(double learningRate)
        {
            for(int filter = 0; filter < numFilters; filter++)
            {
                for(int channel = 0; channel < inputChannels; channel++)
                {
                    for(int row = 0; row < filterHeight; row++)
                    {
                        for(int col = 0; col < filterWidth; col++)
                        {
                            weights[filter, channel, row, col] -= learningRate * gradsWeights[filter, channel, row, col];
                        }
                    }
                }
                bias[filter] -= learningRate * gradsBias[filter];
            }
        }

        public LayerModel ToModel()
        {
            return new ConvolutionalLayerModel
            {
                Type            = "Convolutional",
                Weights         = CloneWeights(),
                Biases          = CloneBias(),
                InputChannels   = inputChannels,
                NumFilters      = numFilters,
                FilterHeight    = filterHeight,
                FilterWidth     = filterWidth,
                Stride          = stride,    
            };
        }

        private double[,,,] CloneWeights()
        {
            double[,,,] weights = new double[numFilters, inputChannels, filterHeight, filterWidth];

            for (int filter = 0; filter < numFilters; filter++)
            {
                for (int channel = 0; channel < inputChannels; channel++)
                {
                    for (int row = 0; row < filterHeight; row++)
                    {
                        for (int col = 0; col < filterWidth; col++)
                        {
                            weights[filter, channel, row, col] = this.weights[filter, channel, row, col];
                        }
                    }
                }
            }

            return weights;
        }
        private double[] CloneBias()
        {
            double[] biases = new double[numFilters];
            for (int filter = 0; filter < numFilters; filter++)
            {
                biases[filter] = bias[filter];
            }

            return biases;
        }


        public static ConvolutionalLayer FromModel(ConvolutionalLayerModel model)
        {
            ConvolutionalLayer layer = new ConvolutionalLayer(model.InputChannels, model.NumFilters, model.FilterHeight, model.FilterWidth, model.Stride);

            layer.SetWeightsAndBiases((double[,,,])model.Weights!.Clone(), (double[])model.Biases!.Clone());

            return layer;
        }

        private void SetWeightsAndBiases(double[,,,] weights, double[] biases)
        {
            for (int filter = 0; filter < numFilters; filter++) 
            {
                for (int channel = 0; channel < inputChannels; channel++)
                {
                    for (int row = 0; row < filterHeight; row++)
                    {
                        for (int col = 0; col < filterWidth; col++)
                        {
                            this.weights[filter, channel, row, col] = weights[filter, channel, row, col];
                        }
                    }
                }
                this.bias[filter] = biases[filter];
            }
        }
        
        private static double NextGaussian()
        {
            double u1 = 1.0 - rand.NextDouble();
            double u2 = 1.0 - rand.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) *
                   Math.Cos(2.0 * Math.PI * u2);
        }
    }
}
