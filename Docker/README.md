# Integrate with Vmeeting

To make RL congestion controller to Vmeeting container,

First, copy & paste below code in docker-compose.prod.yml
```shell
rlcc:
    image: rsw/rlcc:latest
    restart: ${RESTART_POLICY}
    ports:
        - 9005:9005
    build:
        context: ./docker-jitsi-meet/rlcc
        dockerfile: Dockerfile
    networks:
        meet.jitsi:
```

Second, make directory named 'rlcc' inside docker-jitsi-meet
```
vmeeting
+-- docker-jitsi-meet
|   +-- rlcc
```

Third, copy [Dockerfile](./Dockerfile) and [Makefile](./Makefile) and paste inside docker-jitsi-meet/rlcc

Fourth, clone RL_CongestionController inside docker-jitsi-meet/rlcc