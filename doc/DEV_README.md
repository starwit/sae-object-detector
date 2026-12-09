# Build & Development of object detector package
This section contains all information about how to build & run object detector for development purposes

## Inference pipeline

The stage runs as a pipeline of threads (read, decode, inference, output) connected by bounded queues, so the GPU works
on one batch while the CPU decodes the next one and serializes the previous one. The diagram shows the threads, the
queues and where the bottlenecks are. It is an editable draw.io SVG, so you can open it directly in draw.io / diagrams.net.

![Inference pipeline](inference_pipeline.drawio.svg)

## Docker

You can use [docker_build.sh](../docker_build.sh) to build an image for local testing.

Once build you can run Docker image locally like so:
```bash
docker run -it --rm -v $(pwd)/settings.yaml:/code/settings.yaml starwitorg/sae-object-detector:local
```
Please note, that you should provide a settings.yaml that configures application to your needs. See [template](../settings.template.yaml) for how to do that.
