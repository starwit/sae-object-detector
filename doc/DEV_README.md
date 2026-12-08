# Build & Development of object detector package
This section contains all information about how to build & run object detector for development purposes

## Docker

You can use [docker_build.sh](docker_build.sh) to build an image for local testing.

Once build you can run Docker image locally like so:
```bash
docker run -it --rm -v ./settings.yaml:/code/ starwitorg/starwitorg/sae-object-detector:3.0.0
```
Please note, that you should provide a settings.yaml that configures application to your needs. See [template](settings.template.yaml) for how to do that.
