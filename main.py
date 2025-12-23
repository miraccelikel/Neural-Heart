from visualizer import HeartVisualizer

def main():
    print("Starting the Neural Network...")
    viz = HeartVisualizer()
    viz.run("neural_heart.gif")
    print("Process complete. GIF is ready!")

if __name__ == "__main__":
    main()