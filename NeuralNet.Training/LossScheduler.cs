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
        private double learningRate = 0.005;
        private double minimumImprovment = 0.0001;
        private double stagnationThreshold = 5;
        private double learningAdjustment = 0.8;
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
            }
            else
            {
                stagnationCounter++;
            }

            if (stagnationCounter >= stagnationThreshold)
            {
                learningRate *= learningAdjustment;
                stagnationCounter = 0;
            }

            return learningRate;
        }

        private void SmoothedLoss(double currentLoss)
        {
            smoothedLoss = smoothing * currentLoss + (1 - smoothing) * smoothedLoss;
        }


    }


}
