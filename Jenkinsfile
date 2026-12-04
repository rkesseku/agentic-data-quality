// Declarative pipeline: lint, offline tests, offline evaluation gate, image build, Ansible deploy.
// Runs on the local controller defined in jenkins/ (Python, Docker CLI and the host Docker socket).
pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 60, unit: 'MINUTES')
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    parameters {
        booleanParam(name: 'DEPLOY', defaultValue: true, description: 'Deploy the image with Ansible after the gate passes')
        string(name: 'HEALTH_HOST', defaultValue: 'host.docker.internal', description: 'Host the Ansible health check calls (host.docker.internal when Jenkins runs in Docker)')
    }

    environment {
        VENV = "${WORKSPACE}/.venv"
        IMAGE = "agentic-dq:${BUILD_NUMBER}"
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
        CREWAI_DISABLE_TELEMETRY = 'true'
        OTEL_SDK_DISABLED = 'true'
        PYDANTIC_AI_NO_BANNER = '1'
    }

    stages {
        stage('Set up Python') {
            steps {
                sh '''
                    python3 -m venv "$VENV"
                    "$VENV/bin/pip" install --quiet --upgrade pip
                    "$VENV/bin/pip" install --quiet -e ".[dev]"
                '''
            }
        }

        stage('Lint') {
            steps {
                sh '"$VENV/bin/ruff" check src tests'
            }
        }

        stage('Unit tests (offline)') {
            steps {
                sh 'mkdir -p reports && "$VENV/bin/pytest" -q --junitxml=reports/junit.xml'
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'reports/junit.xml'
                }
            }
        }

        stage('Offline evaluation gate') {
            steps {
                // Fails when any framework returns a schema-invalid report or the rules
                // baseline F1 drops below the stored value in ci/eval_baseline.json.
                sh '"$VENV/bin/adq" evaluate --mode offline --out reports/eval --gate ci/eval_baseline.json'
            }
            post {
                always {
                    archiveArtifacts allowEmptyArchive: true, artifacts: 'reports/eval/**'
                }
            }
        }

        stage('Build image') {
            steps {
                sh 'docker build -t "$IMAGE" -t agentic-dq:latest .'
            }
        }

        stage('Deploy with Ansible') {
            when {
                expression { return params.DEPLOY }
            }
            steps {
                sh '''
                    "$VENV/bin/pip" install --quiet -r requirements-deploy.txt
                    cd ansible
                    "$VENV/bin/ansible-galaxy" collection install -r requirements.yml
                    "$VENV/bin/ansible-playbook" site.yml \
                        -e adq_api_image="$IMAGE" \
                        -e adq_api_bind_address=0.0.0.0 \
                        -e adq_api_health_host="$HEALTH_HOST"
                '''
            }
        }
    }

    post {
        always {
            cleanWs(deleteDirs: true, notFailBuild: true, patterns: [[pattern: '.venv/**', type: 'INCLUDE']])
        }
    }
}
