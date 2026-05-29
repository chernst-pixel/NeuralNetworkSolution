namespace NeuralNet.Core.Models
{
    public class MaxPooling2DLayerModel : LayerModel
    {
        public string   Type        { get; set; }
        public int      PoolSize    { get; set; }
        public int      Stride      { get; set; }
    }
}
