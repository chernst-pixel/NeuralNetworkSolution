using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNet.Training
{
    internal class LossScheduler
    {
        private double smoothing = 0.1;
        private double smoothedLoss = 0.0;
        private double learningRate = 0.000001;
        private double minimumImprovment = 0.0001;
        private double stagnationThreshold = 5;
        private double learningAdjustment = 0.5;
        private int stagnationCounter = 0;
        private double bestLoss = double.MaxValue;
        public LossScheduler() { }

        public double UpdateLearningRate(double currentLoss)
        {
            SmoothedLoss(currentLoss);

            bool improved = smoothedLoss < bestLoss - minimumImprovment;

            if (improved)
            {
                bestLoss = smoothedLoss;
                stagnationCounter = 0;
                System.Diagnostics.Debug.WriteLine($"Improved");
            }
            else
            {
                stagnationCounter++;
                System.Diagnostics.Debug.WriteLine($"No Improvement: {stagnationCounter}/{stagnationThreshold}");
            }

            if (stagnationCounter >= stagnationThreshold)
            {
                learningRate *= learningAdjustment;
                stagnationCounter = 0;
                System.Diagnostics.Debug.WriteLine($"Learning Rate Adjusted: {learningRate}");
            }

            return learningRate;
        }

        private void SmoothedLoss(double currentLoss)
        {
            smoothedLoss = smoothing * currentLoss + (1 - smoothing) * smoothedLoss;
        }


    }


}
