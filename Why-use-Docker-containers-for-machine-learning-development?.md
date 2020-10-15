Source: https://aws.amazon.com/es/blogs/opensource/why-use-docker-containers-for-machine-learning-development/

# Machine learning development environment: Bare necessities

Let’s start with what the four basic ingredients you need for a machine learning development environment:

1. **Compute**: High-performance CPUs and GPUs to train models.
2. **Storage**: For large training datasets and metadata you generated during training.
3. **Frameworks and libraries**: To provide APIs and execution environment for training.
4. **Source control**: For collaboration, backup, and automation.

At some point in your machine learning development process, you’ll hit one of these two walls:

1. You’re experimenting and you have too many variations of your training scripts to run, and you're bottlenecked by your single machine.
2. You’re running training on a large model with a large dataset, and it’s not feasible to run on your single machine and get results in a reasonable amount of time.