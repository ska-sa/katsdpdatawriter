ARG KATSDPDOCKERBASE_REGISTRY=harbor.sdp.kat.ac.za/dpp

FROM $KATSDPDOCKERBASE_REGISTRY/docker-base-build AS build


# Install dependencies
COPY --chown=kat:kat requirements.txt /tmp/install/requirements.txt

RUN uv pip install --no-deps -r /tmp/install/requirements.txt && \
    uv pip check
# Install the current package
COPY --chown=kat:kat . /tmp/install/katsdpdatawriter

RUN cd /tmp/install/katsdpdatawriter && \
    uv pip install --no-deps . && \
    uv pip check

#######################################################################

FROM $KATSDPDOCKERBASE_REGISTRY/docker-base-runtime
LABEL maintainer="sdpdev+katsdpdatawriter@ska.ac.za"

COPY --from=build --chown=kat:kat /home/kat/ve3 /home/kat/ve3
ENV PATH="$PATH_PYTHON3" VIRTUAL_ENV="$VIRTUAL_ENV_PYTHON3"

# katcp for vis_writer
EXPOSE 2046
# katcp for flag_writer
EXPOSE 2052
