# Stage 1: Build the executable Spring Boot fat JAR with Maven + Java 21
FROM maven:3.9.9-eclipse-temurin-21 AS build
WORKDIR /app

# Copy pom.xml first to leverage Docker layer caching for dependencies
COPY pom.xml ./
RUN mvn -B -q dependency:go-offline || true

# Copy source code and package (tests run in CI / locally under the offline profile)
COPY src src
RUN mvn -B package -DskipTests

# Stage 2: Run the JAR in a smaller Java 21 JRE image (tuned for 512 MB free tiers)
FROM eclipse-temurin:21-jre
WORKDIR /app

COPY --from=build /app/target/edith-0.0.1-SNAPSHOT.jar app.jar

EXPOSE 8080

ENTRYPOINT ["java", "-XX:+UseContainerSupport", "-XX:MaxRAMPercentage=75.0", "-jar", "app.jar"]
