using NeuralNet.Core;
using NeuralNet.Core.Serialization;

namespace NeuralNet.Training
{
    public class Epoch
    {
        private List<Data>      trainings_data;
        private string          default_path = @"MNIST\train";
        private static Random   random = new Random();
        private LossScheduler loss_scheduler = new LossScheduler();

        public double[] RunEpoch(int epochs, IProgress<int[]> progress, NeuralNetwork network)
        {
            int      batch_progress;
            int      list_length            = trainings_data.Count;
            int      epoch_progress         = 0;
            int      batch_size             = 32;
            int      evaluation_cycle       = 5;
            int      evaluation_progress    = 0;
            double   cycle_loss             = 0.0;
            double   batch_loss             = 0.0;
            double   learningRate           = 0.000001;
            double[] losses = new double[epochs];
            
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                Shuffle<Data>(trainings_data);
                batch_progress = 0;
                epoch_progress = 0;

                //Epoch
                foreach (Data data in trainings_data)
                {
                    batch_progress++;

                    batch_loss +=  network.TrainSample(data.input, data.lable, learningRate);
                    losses[epoch] += batch_loss;

                    //Batch Evaluation
                    if (batch_progress >= batch_size)
                    {
                        epoch_progress += batch_progress;
                        progress.Report([epoch_progress, batch_progress, list_length]);
                        batch_loss /= batch_progress;
                        cycle_loss += batch_loss;
                        batch_loss = 0.0;
                        batch_progress = 0;

                        evaluation_progress++;
                    }

                    //Cycle Evaluation
                    if(evaluation_progress >= evaluation_cycle)
                    {
                        cycle_loss /= evaluation_progress;

                        learningRate = loss_scheduler.UpdateLearningRate(cycle_loss);

                        evaluation_progress = 0;
                    }
                }

                //Epoch CLean Up
                if (batch_progress > 0)
                {
                    epoch_progress = +batch_progress;
                    progress.Report([epoch, epoch_progress, list_length]);
                    batch_loss /= batch_progress;

                    // adjust_learning_rate(epoch_loss)
                    batch_loss = 0.0;
                    batch_progress = 0;

                }


                //End Of Epoch
                losses[epoch] /= list_length;
                //Serialization.Serialize(network);
            }
            
            //End of Training
            return losses;
        }

        public void LoadData(IProgress<int> progress, string path = null)
        {
            if(path != null) trainings_data = Data.LoadData(path, progress);
            else             trainings_data = Data.LoadData(Serialization.GetPathToFolder(default_path), progress);
        }

        private static void Shuffle<T>(IList<T> list)
        {
            int    index  = list.Count;
            while (index > 1)
            {
                index--;
                int j = random.Next(index + 1);
                (list[j], list[index]) = (list[index], list[j]);
            }
        }
    }
}
