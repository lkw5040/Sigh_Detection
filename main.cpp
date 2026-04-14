#include "Project.h"
#include <iostream>

int main() {
    CProject project;
    std::string imgPath = "./data/images/"; // 이미지 폴더 경로
    bool first = true;

    for (const auto& entry : std::filesystem::directory_iterator(imgPath)) {
        cv::Mat img = cv::imread(entry.path().string());
        if (img.empty()) continue;

        project.m_ProcessingFileName = entry.path().string();
        cv::Mat result;
        project.Run3(img, result, "frame", first, true);
        first = false;

        cv::imshow("Detection Result", result);
        if (cv::waitKey(10) == 27) break; // ESC 누르면 중단
    }

    // [6] 최종 지표 계산
    double prec = (double)project.m_nTP / (project.m_nTP + project.m_nFP);
    double recall = (double)project.m_nTP / (project.m_nTP + project.m_nFN);
    double f1 = 2 * (prec * recall) / (prec + recall);

    printf("\n--- Final Performance ---\n");
    printf("Precision: %.2f\nRecall: %.2f\nF1-Score: %.2f\n", prec, recall, f1);

    return 0;
}