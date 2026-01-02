/**
 * Neural Network from Scratch in C++
 * ===================================
 * 외부 라이브러리 없이 순수 C++로 구현한 신경망
 * 
 * 컴파일: g++ -std=c++17 -O2 neural_network.cpp -o nn
 * 실행: ./nn
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <functional>
#include <iomanip>
#include <algorithm>
#include <numeric>

// =============================================================================
// 1. Matrix 클래스 - NumPy의 ndarray 역할
// =============================================================================
class Matrix {
public:
    std::vector<std::vector<double>> data;
    size_t rows, cols;

    // 생성자들
    Matrix() : rows(0), cols(0) {}
    
    Matrix(size_t r, size_t c, double init_val = 0.0) 
        : rows(r), cols(c), data(r, std::vector<double>(c, init_val)) {}

    // 랜덤 초기화 (He initialization)
    static Matrix random(size_t r, size_t c, double scale = 1.0) {
        Matrix m(r, c);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<> dist(0.0, scale);
        
        for (size_t i = 0; i < r; ++i)
            for (size_t j = 0; j < c; ++j)
                m.data[i][j] = dist(gen);
        return m;
    }

    // 행렬 곱셈: C = A * B
    Matrix dot(const Matrix& other) const {
        if (cols != other.rows) {
            throw std::invalid_argument("Matrix dimensions mismatch for dot product");
        }
        Matrix result(rows, other.cols);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < other.cols; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < cols; ++k) {
                    sum += data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        return result;
    }

    // 전치 행렬
    Matrix transpose() const {
        Matrix result(cols, rows);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[j][i] = data[i][j];
        return result;
    }

    // Element-wise 연산들
    Matrix operator+(const Matrix& other) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] + other.data[i][j];
        return result;
    }

    Matrix operator-(const Matrix& other) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] - other.data[i][j];
        return result;
    }

    Matrix operator*(const Matrix& other) const {  // Hadamard product
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] * other.data[i][j];
        return result;
    }

    Matrix operator*(double scalar) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] * scalar;
        return result;
    }

    // Broadcast addition (bias 추가용)
    Matrix addBias(const Matrix& bias) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = data[i][j] + bias.data[i][0];
        return result;
    }

    // 열 방향 합계 (gradient 계산용)
    Matrix sumCols() const {
        Matrix result(rows, 1);
        for (size_t i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (size_t j = 0; j < cols; ++j)
                sum += data[i][j];
            result.data[i][0] = sum;
        }
        return result;
    }

    // 전체 평균
    double mean() const {
        double sum = 0.0;
        for (const auto& row : data)
            for (double val : row)
                sum += val;
        return sum / (rows * cols);
    }

    // 함수 적용 (활성화 함수용)
    Matrix apply(std::function<double(double)> func) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                result.data[i][j] = func(data[i][j]);
        return result;
    }

    void print(const std::string& name = "") const {
        if (!name.empty()) std::cout << name << " (" << rows << "x" << cols << "):\n";
        for (const auto& row : data) {
            for (double val : row)
                std::cout << std::fixed << std::setprecision(4) << std::setw(10) << val;
            std::cout << "\n";
        }
    }
};


// =============================================================================
// 2. 활성화 함수
// =============================================================================
namespace Activation {
    // Sigmoid
    inline double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-std::clamp(x, -500.0, 500.0)));
    }
    
    inline double sigmoid_derivative(double a) {
        return a * (1.0 - a);
    }

    // ReLU
    inline double relu(double x) {
        return std::max(0.0, x);
    }
    
    inline double relu_derivative(double x) {
        return x > 0 ? 1.0 : 0.0;
    }

    // Tanh
    inline double tanh_act(double x) {
        return std::tanh(x);
    }
    
    inline double tanh_derivative(double a) {
        return 1.0 - a * a;
    }
}


// =============================================================================
// 3. Dense Layer (완전연결층)
// =============================================================================
class DenseLayer {
public:
    Matrix W, b;           // 가중치와 편향
    Matrix dW, db;         // 기울기
    Matrix cache_X, cache_Z, cache_A;  // 역전파용 캐시
    
    std::string activation_type;
    std::function<double(double)> activation;
    std::function<double(double)> activation_deriv;
    
    size_t input_size, output_size;

    DenseLayer(size_t in_size, size_t out_size, const std::string& act = "relu")
        : input_size(in_size), output_size(out_size), activation_type(act) {
        
        // He or Xavier initialization
        double scale = (act == "relu") 
            ? std::sqrt(2.0 / in_size)   // He
            : std::sqrt(1.0 / in_size);  // Xavier
        
        W = Matrix::random(out_size, in_size, scale);
        b = Matrix(out_size, 1, 0.0);

        // 활성화 함수 설정
        if (act == "relu") {
            activation = Activation::relu;
            activation_deriv = Activation::relu_derivative;
        } else if (act == "sigmoid") {
            activation = Activation::sigmoid;
            activation_deriv = Activation::sigmoid_derivative;
        } else if (act == "tanh") {
            activation = Activation::tanh_act;
            activation_deriv = Activation::tanh_derivative;
        } else {
            activation = [](double x) { return x; };
            activation_deriv = [](double x) { return 1.0; };
        }
    }

    /**
     * Forward Propagation
     * Z = W·X + b
     * A = activation(Z)
     */
    Matrix forward(const Matrix& X) {
        cache_X = X;
        cache_Z = W.dot(X).addBias(b);
        cache_A = cache_Z.apply(activation);
        return cache_A;
    }

    /**
     * Backward Propagation
     * Chain Rule을 사용하여 기울기 계산
     */
    Matrix backward(const Matrix& dA) {
        size_t m = cache_X.cols;  // batch size
        
        // dZ = dA * activation'(Z or A)
        Matrix dZ(dA.rows, dA.cols);
        for (size_t i = 0; i < dA.rows; ++i) {
            for (size_t j = 0; j < dA.cols; ++j) {
                double deriv = (activation_type == "relu")
                    ? activation_deriv(cache_Z.data[i][j])
                    : activation_deriv(cache_A.data[i][j]);
                dZ.data[i][j] = dA.data[i][j] * deriv;
            }
        }

        // dW = (1/m) * dZ · X^T
        dW = dZ.dot(cache_X.transpose()) * (1.0 / m);
        
        // db = (1/m) * sum(dZ, axis=1)
        db = dZ.sumCols() * (1.0 / m);
        
        // dX = W^T · dZ (이전 층으로 전달)
        return W.transpose().dot(dZ);
    }

    void updateWeights(double learning_rate) {
        for (size_t i = 0; i < W.rows; ++i) {
            for (size_t j = 0; j < W.cols; ++j) {
                W.data[i][j] -= learning_rate * dW.data[i][j];
            }
            b.data[i][0] -= learning_rate * db.data[i][0];
        }
    }
};


// =============================================================================
// 4. Neural Network 클래스
// =============================================================================
class NeuralNetwork {
public:
    std::vector<DenseLayer> layers;
    double learning_rate;

    NeuralNetwork(double lr = 0.01) : learning_rate(lr) {}

    void addLayer(size_t in_size, size_t out_size, const std::string& activation = "relu") {
        layers.emplace_back(in_size, out_size, activation);
    }

    Matrix forward(const Matrix& X) {
        Matrix output = X;
        for (auto& layer : layers) {
            output = layer.forward(output);
        }
        return output;
    }

    void backward(const Matrix& y_pred, const Matrix& y_true) {
        // Binary Cross Entropy derivative
        Matrix dA(y_pred.rows, y_pred.cols);
        for (size_t i = 0; i < y_pred.rows; ++i) {
            for (size_t j = 0; j < y_pred.cols; ++j) {
                double yp = std::clamp(y_pred.data[i][j], 1e-15, 1.0 - 1e-15);
                double yt = y_true.data[i][j];
                dA.data[i][j] = (yp - yt) / (yp * (1.0 - yp)) / y_true.cols;
            }
        }

        // 역순으로 역전파
        for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
            dA = it->backward(dA);
        }
    }

    void updateWeights() {
        for (auto& layer : layers) {
            layer.updateWeights(learning_rate);
        }
    }

    // Binary Cross Entropy Loss
    double computeLoss(const Matrix& y_pred, const Matrix& y_true) {
        double loss = 0.0;
        for (size_t i = 0; i < y_pred.rows; ++i) {
            for (size_t j = 0; j < y_pred.cols; ++j) {
                double yp = std::clamp(y_pred.data[i][j], 1e-15, 1.0 - 1e-15);
                double yt = y_true.data[i][j];
                loss -= yt * std::log(yp) + (1.0 - yt) * std::log(1.0 - yp);
            }
        }
        return loss / y_pred.cols;
    }

    double computeAccuracy(const Matrix& y_pred, const Matrix& y_true) {
        int correct = 0;
        for (size_t j = 0; j < y_pred.cols; ++j) {
            int pred = (y_pred.data[0][j] > 0.5) ? 1 : 0;
            int actual = static_cast<int>(y_true.data[0][j]);
            if (pred == actual) correct++;
        }
        return 100.0 * correct / y_pred.cols;
    }

    void fit(const Matrix& X, const Matrix& y, int epochs, int verbose = 100) {
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            // Forward
            Matrix y_pred = forward(X);
            
            // Loss & Accuracy
            double loss = computeLoss(y_pred, y);
            double accuracy = computeAccuracy(y_pred, y);
            
            // Backward
            backward(y_pred, y);
            
            // Update
            updateWeights();
            
            if (verbose > 0 && epoch % verbose == 0) {
                std::cout << "Epoch " << std::setw(5) << epoch << "/" << epochs
                          << " - Loss: " << std::fixed << std::setprecision(6) << loss
                          << " - Accuracy: " << std::setprecision(2) << accuracy << "%\n";
            }
        }
    }

    void summary() {
        std::cout << "\n========================================\n";
        std::cout << "Neural Network Summary\n";
        std::cout << "========================================\n";
        int total_params = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            int params = l.W.rows * l.W.cols + l.b.rows;
            total_params += params;
            std::cout << "Layer " << i + 1 << ": " << l.input_size << " -> " << l.output_size
                      << " (" << l.activation_type << ") - Params: " << params << "\n";
        }
        std::cout << "----------------------------------------\n";
        std::cout << "Total Parameters: " << total_params << "\n";
        std::cout << "========================================\n\n";
    }
};


// =============================================================================
// 5. Main - XOR 문제 학습
// =============================================================================
int main() {
    std::cout << "=========================================\n";
    std::cout << "Neural Network from Scratch in C++\n";
    std::cout << "=========================================\n";

    // XOR 데이터 준비
    Matrix X(2, 4);
    X.data = {{0, 0, 1, 1},
              {0, 1, 0, 1}};

    Matrix y(1, 4);
    y.data = {{0, 1, 1, 0}};

    std::cout << "\nXOR 진리표:\n";
    for (size_t i = 0; i < 4; ++i) {
        std::cout << "  " << X.data[0][i] << " XOR " << X.data[1][i] 
                  << " = " << y.data[0][i] << "\n";
    }

    // 신경망 구성: 2 -> 8 -> 4 -> 1
    NeuralNetwork nn(0.5);  // learning_rate = 0.5
    nn.addLayer(2, 8, "relu");
    nn.addLayer(8, 4, "relu");
    nn.addLayer(4, 1, "sigmoid");
    nn.summary();

    // 학습 전 예측
    std::cout << "학습 전 예측:\n";
    Matrix pred_before = nn.forward(X);
    for (size_t i = 0; i < 4; ++i) {
        std::cout << "  " << X.data[0][i] << " XOR " << X.data[1][i] 
                  << " = " << std::fixed << std::setprecision(4) 
                  << pred_before.data[0][i] << "\n";
    }

    // 학습
    std::cout << "\n학습 시작...\n";
    nn.fit(X, y, 5000, 1000);

    // 학습 후 예측
    std::cout << "\n학습 후 예측:\n";
    Matrix pred_after = nn.forward(X);
    for (size_t i = 0; i < 4; ++i) {
        int predicted = (pred_after.data[0][i] > 0.5) ? 1 : 0;
        int actual = static_cast<int>(y.data[0][i]);
        std::string status = (predicted == actual) ? "✓" : "✗";
        std::cout << "  " << X.data[0][i] << " XOR " << X.data[1][i] 
                  << " = " << std::fixed << std::setprecision(4) 
                  << pred_after.data[0][i] << " (-> " << predicted << ") " << status << "\n";
    }

    return 0;
}
