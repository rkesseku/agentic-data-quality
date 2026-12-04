FROM jenkins/jenkins:lts-jdk17

USER root
# Python for the pipeline stages, the Docker CLI for the image build (the daemon is the
# host's, reached through the mounted socket) and git for checkout.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-pip docker.io git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

USER jenkins
COPY --chown=jenkins:jenkins plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt

COPY --chown=jenkins:jenkins casc.yaml /usr/share/jenkins/casc/casc.yaml
ENV CASC_JENKINS_CONFIG=/usr/share/jenkins/casc/casc.yaml \
    JAVA_OPTS="-Djenkins.install.runSetupWizard=false -Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true"
