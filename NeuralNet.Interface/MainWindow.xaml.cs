using NeuralNet.Core;
using NeuralNet.Core.Serialization;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace NeuralNet.Interface
{
    public partial class MainWindow : Window
    {
        WriteableBitmap drawn_digit;
        NeuralNetwork   network;
        public MainWindow()
        {
            InitializeComponent();
            drawn_digit         = new WriteableBitmap(28, 28, 96, 96, PixelFormats.Bgra32, null);
            img_drawing.Source  = drawn_digit;

            try
            {
                network = Serialization.Deserialize();
            }
            catch(Exception e) 
            {
                txb_error.Text = $" {e.Message} \nFehler beim Laden";
            }
        }

        private void img_drawing_MouseMove(object sender, MouseEventArgs e)
        {
            if (e.LeftButton == MouseButtonState.Pressed)
            {
                DrawPixel(e);
            }
        }
        private void DrawPixel(MouseEventArgs e)
        {
            var positon    = e.GetPosition(img_drawing);
            int x          = (int)(positon.X * 28 / img_drawing.ActualWidth);
            int y          = (int)(positon.Y * 28 / img_drawing.ActualHeight);
            int pen_width  = 2;
            int pen_height = 2;

            byte[] color  = new byte[pen_width * pen_height * 4];
            for(int pixel = 0; pixel < color.Length; pixel += 4)
            {
                color[pixel]     = 0;
                color[pixel + 1] = 0;
                color[pixel + 2] = 0;
                color[pixel + 3] = 255;
            }

            if (x >= 0 && x < 28 && y >= 0 && y < 28)
            {
                drawn_digit.WritePixels(new Int32Rect(x, y, pen_width, pen_height), color, pen_width * 4, 0);
            }
        }

        private void btn_send_Click(object sender, RoutedEventArgs e)
        {

            //double[] answer     =   network.Predict(ScaleAndCenter( GetImageValues()));
            double[] answer = network.Predict(GetImageValues());

            lbl_result.Content  =   $"0 : {answer[0]:0.00}\n" +
                                    $"1 : {answer[1]:0.00}\n" +
                                    $"2 : {answer[2]:0.00}\n" +
                                    $"3 : {answer[3]:0.00}\n" +
                                    $"4 : {answer[4]:0.00}\n" +
                                    $"5 : {answer[5]:0.00}\n" +
                                    $"6 : {answer[6]:0.00}\n" +
                                    $"7 : {answer[7]:0.00}\n" +
                                    $"8 : {answer[8]:0.00}\n"+
                                    $"9 : {answer[9]:0.00}";
        }

        private double[,,] GetImageValues()
        {
            int     width       = drawn_digit.PixelWidth;
            int     height      = drawn_digit.PixelHeight;
            int     stride      = width * 4;

            byte[]  pixels      = new byte[height * stride];
            drawn_digit.CopyPixels(pixels, stride, 0);

            double[,,] values = new double[1, height, width ];

            for(int row = 0; row < height; row++)
            {
                for(int col = 0; col < width; col++)
                {
                    int     index   = row * stride + col * 4;
                    byte    b       = pixels[index];
                    byte    g       = pixels[index + 1];
                    byte    r       = pixels[index + 2];

                    double gray         = ((double)r + (double)g + (double)b) / 3 / 255.0;
                    values[0, row, col] = 1.0 - gray;
                }
            }

            return values;
        }

        private void btn_clear_Click(object sender, RoutedEventArgs e)
        {
            drawn_digit         = new WriteableBitmap(28, 28, 96, 96, PixelFormats.Bgra32, null);
            img_drawing.Source  = drawn_digit;

            int stride = 28 * 4;
            byte[] white = new byte[28 * 28 * 4];

            for (int i = 0; i < white.Length; i += 4)
            {
                white[i]        = 255; 
                white[i + 1]    = 255; 
                white[i + 2]    = 255; 
                white[i + 3]    = 255; 
            }

            drawn_digit.WritePixels(new Int32Rect(0, 0, 28, 28), white, stride, 0);

            lbl_result.Content = "";

        }


        private double[,,] ScaleAndCenter(double[,,] input)
        {
            int channels    = input.GetLength(0);
            int height      = input.GetLength(1);
            int width       = input.GetLength(2);

            int minRow = height, maxRow = 0;
            int minCol = width, maxCol = 0;

            for (int row = 0; row < height; row++)
            {
                for (int col = 0; col < width; col++)
                {
                    if (input[0, row, col] > 0.1) 
                    {
                        if (row < minRow) minRow = row;
                        if (row > maxRow) maxRow = row;
                        if (col < minCol) minCol = col;
                        if (col > maxCol) maxCol = col;
                    }
                }
            }

            if (maxRow < minRow || maxCol < minCol)
            {
                return input; 
            }

            int     boxHeight   = maxRow - minRow + 1;
            int     boxWidth    = maxCol - minCol + 1;
            double  scale       = Math.Min(20.0 / boxHeight, 20.0 / boxWidth);


            int         newHeight   = (int)(boxHeight * scale);
            int         newWidth    = (int)(boxWidth * scale);
            double[,]   scaled      = new double[newHeight, newWidth];


            for (int row = 0; row < newHeight; row++)
            {
                for (int col = 0; col < newWidth; col++)
                {
                    int srcRow = Math.Min(maxRow, minRow + (int)(row / scale));
                    int srcCol = Math.Min(maxCol, minCol + (int)(col / scale));

                    scaled[row, col] = input[0, srcRow, srcCol];
                }
            }

            double[,,] result = new double[1, 28, 28];

            int offsetRow = (28 - newHeight) / 2;
            int offsetCol = (28 - newWidth) / 2;

            for (int row = 0; row < newHeight; row++)
            {
                for (int col = 0; col < newWidth; col++)
                {
                    result[0, row + offsetRow, col + offsetCol] = scaled[row, col];
                }
            }


            return result;
        }

    }
}
