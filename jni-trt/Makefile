JAVAC = javac
JAVA_HOME = /usr/lib/jvm/java-11-openjdk-amd64
CXX = g++
CXXFLAGS = -I$(JAVA_HOME)/include -I$(JAVA_HOME)/include/linux
CXXFLAGS += -I/usr/local/cuda/include
CXXFLAGS += -Wall
CXXFLAGS += -fPIC
LDFLAGS =  -L/usr/local/cuda/lib64 -lcudart_static -lnvinfer

all: org/jtensorrt/Main.class org/jtensorrt/TRTRun.class libTRTRun.so trt_c_api.o trt_c_api jtensorrt.jar

trt_c_api.o: trt_c_api.cpp trt_c_api.h
	$(CXX) $(CXXFLAGS) -c trt_c_api.cpp

trt_c_api: trt_c_api.o
	$(CXX) $(CXXFLAGS) -o $@ trt_c_api.o  $(LDFLAGS)

org/jtensorrt/TRTRun.class generated/org_jtensorrt_TRTRun.h: org/jtensorrt/TRTRun.java
	$(JAVAC) org/jtensorrt/TRTRun.java -h generated/

TRTRun.o: TRTRun.cpp generated/org_jtensorrt_TRTRun.h
	$(CXX) $(CXXFLAGS) -c TRTRun.cpp

org/jtensorrt/Main.class: org/jtensorrt/Main.java org/jtensorrt/TRTRun.class
	$(JAVAC) org/jtensorrt/Main.java
	
libTRTRun.so: TRTRun.o trt_c_api.o
	$(CXX) $(CXXFLAGS) -o $@ TRTRun.o trt_c_api.o $(LDFLAGS) -shared

jtensorrt.jar: org/jtensorrt/Main.class org/jtensorrt/TRTRun.class
	jar -c -e org.jtensorrt.Main -f jtensorrt.jar org/jtensorrt/* libTRTRun.so trt_c_api

install: libTRTRun.so jtensorrt.jar
	@echo "Installing library to /usr/java/packages/lib"
	mkdir -p /usr/java/packages/lib
	cp libTRTRun.so /usr/java/packages/lib

	@echo "Installing JAR to maven local repository"
	mvn install:install-file \
		-Dfile=jtensorrt.jar \
		-DgroupId=org.jtensorrt \
		-DartifactId=jtensorrt \
		-Dversion=1.0.0 \
		-Dpackaging=jar \
		-DgeneratePom=true
	@echo "Installation complete. To verify, run:"
	@echo "# java -jar jtensorrt.jar"

clean:
	find . -name "*.class" -delete
	rm -f generated/*
	rm -f *.o *.so
	rm -f trt_c_api jtensorrt.jar
	echo $(objects)

.PHONY: clean
