namespace NeuralNet.Core.Models
{
    public class ConvolutionalLayerModel : LayerModel
    {
        public double[,,,]  Weights         { get; set; }
        public double[]     Biases          { get; set; }

        public int          InputChannels   { get; set; }
        public int          NumFilters      { get; set; }
        public int          FilterHeight    { get; set; }
        public int          FilterWidth     { get; set; }
        public int          Stride          { get; set; }

    }
}
