import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from network import HeartNN
from training import training_data


class HeartVisualizer:

    def __init__(self):
        # Load the parametric training data
        self.x_train, self.y_train = training_data()

        # Initialize the network with a 1-16-16-2 architecture
        self.nn = HeartNN(layers=[1, 16, 16, 2])

        # History tracking for live plotting
        self.loss_history = []
        self.iter_history = []
        self.total_trained_iters = 0

    def run(self, filename="neural_heart.gif"):
        # Set dark theme for professional dashboard aesthetic
        plt.style.use('dark_background')
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), facecolor='black')

        # --- Panel 1: Heart Evolution (Art) ---
        ax1.set_title("Neural Network Art Evolution", color='white')
        ax1.axis('off')

        # --- Panel 2: Learning Progress (MSE) ---
        ax2.set_title("Learning Progress (MSE Loss)", color='white')
        ax2.set_xlabel("Total Iterations", color='gray')
        ax2.set_ylabel("Mean Squared Error", color='gray')
        loss_line, = ax2.plot([], [], color='#FF5733', lw=2)

        # --- Panel 3: Weight Heatmap (W2) ---
        ax3.set_title("Hidden Layer Weights (W2)", color='white')
        img_w = ax3.imshow(self.nn.weights[1], cmap='magma', aspect='auto')
        fig.colorbar(img_w, ax=ax3)

        def update(frame):

            current_steps = int(1 + (frame ** 3) * 0.0001)

            current_loss = 0
            for _ in range(current_steps):
                # Execute Adam-optimized training step
                current_loss = self.nn.train_step(self.x_train, self.y_train, lr=0.0015)
                self.total_trained_iters += 1

            # 1. Update Art Panel with ghostly trail effect
            activations, _ = self.nn.forward(self.x_train)
            output = activations[-1]
            # Low alpha (0.08) creates the characteristic 'Zen' look
            ax1.plot(output[0], output[1], color=(0.99, 0.46, 0.86, 0.08), lw=0.4)

            # 2. Update Loss Progress Panel
            self.loss_history.append(current_loss)
            self.iter_history.append(self.total_trained_iters)
            loss_line.set_data(self.iter_history, self.loss_history)

            # Rescale axes to fit new data
            ax2.relim()
            ax2.autoscale_view()

            # 3. Update Weights Heatmap Panel
            img_w.set_data(self.nn.weights[1])
            img_w.set_clim(self.nn.weights[1].min(), self.nn.weights[1].max())

            return loss_line, img_w

        # Configure animation
        animation = FuncAnimation(fig, update, frames=300, blit=False)
        print(f"Rendering cinematic GIF... Please wait.")
        writer = PillowWriter(fps=25)
        animation.save(filename, writer=writer)
        plt.close()

